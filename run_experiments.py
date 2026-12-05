"""Kịch bản thực nghiệm tự động Chương 4 (TN-01, TN-02, TN-03) -> xuất outputs/CHAPTER4_EVIDENCE.md."""

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import statistics
import sys
from typing import Any, Optional, Sequence

from dotenv import load_dotenv

from src.agents import CommitAnalyzerAgents, DEFAULT_MODEL, verify_defense_questions
from src.extractor import fetch_commits, load_config, parse_github_url
from src.models import CleanedCommit, CommitEvaluation, DefenseQuestionSet
from src.preprocessor import parse_filtered_diff_files, preprocess_commits
from src.report import QUESTION_LEVEL_LABELS, _escape_md_cell
from src.scorer import (
    DEFAULT_TOP_K_COMMITS,
    ScoringResult,
    compute_commit_score,
    resolve_w_type,
    score_and_aggregate,
    select_top_commits_for_defense,
)

# Thay thế bằng URL GitHub repository thực nghiệm của bạn hoặc truyền qua --url
DEFAULT_REPO_URL = "https://github.com/Luclvan/onlinecourse.git"
DEFAULT_EVIDENCE_PATH = Path("outputs/CHAPTER4_EVIDENCE.md")
TN02_COMMIT_COUNT = 10
TN02_REPEAT_RUNS = 3


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho kịch bản thực nghiệm."""
    parser = argparse.ArgumentParser(
        description="Chạy tự động 3 kịch bản thực nghiệm Chương 4 (TN-01, TN-02, TN-03)."
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_REPO_URL,
        help="URL repository GitHub cần thực nghiệm (mặc định lấy từ DEFAULT_REPO_URL)",
    )
    parser.add_argument(
        "--branch",
        default=None,
        help="Tên nhánh cần phân tích (mặc định: nhánh mặc định của repository)",
    )
    parser.add_argument(
        "--max-commits",
        type=int,
        default=35,
        help="Số lượng commit tối đa cần phân tích (mặc định: 35)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Đường dẫn tệp cấu hình config.yaml",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model Gemini sử dụng (mặc định: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_EVIDENCE_PATH),
        help="Đường dẫn tệp Markdown đầu ra (mặc định: outputs/CHAPTER4_EVIDENCE.md)",
    )
    return parser.parse_args(argv)


def _get_dominant_category(category_counts: dict[str, int], total_commits: int) -> str:
    """Xác định loại công việc chủ yếu của một thành viên."""
    if not category_counts:
        return "N/A"
    ranked = sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_cat, top_cnt = ranked[0]
    if top_cnt == 0:
        return "N/A"
    tied = [f"{cat} ({cnt}/{total_commits})" for cat, cnt in ranked if cnt == top_cnt]
    return ", ".join(tied[:2])


def select_tn02_commits(
    cleaned_commits: Sequence[CleanedCommit],
    evaluations: Sequence[CommitEvaluation],
    limit: int = TN02_COMMIT_COUNT,
) -> list[CleanedCommit]:
    """
    Chọn cố định tối đa `limit` (10) commit có nội dung code logic để kiểm thử độ ổn định TN-02.
    Ưu tiên các commit không rỗng thuộc nhóm logic (`feat`, `fix`, `refactor`, `test`).
    """
    logic_categories = {"feat", "fix", "refactor", "test"}
    primary = [
        commit
        for commit, ev in zip(cleaned_commits, evaluations)
        if not commit.is_empty_after_filter and ev.category in logic_categories
    ]
    if len(primary) >= limit:
        return primary[:limit]

    chosen_shas = {c.sha for c in primary}
    secondary = [
        commit
        for commit in cleaned_commits
        if not commit.is_empty_after_filter and commit.sha not in chosen_shas
    ]
    return (primary + secondary)[:limit]


def compute_tn02_metrics(
    selected_commits: Sequence[CleanedCommit],
    repeat_evaluations: Sequence[Sequence[CommitEvaluation]],
    w_type_map: dict[str, float],
) -> dict[str, Any]:
    """
    Tính toán bộ chỉ số TN-02 từ 3 lượt chấm độc lập trên 10 commit cố định:
    - Tổng điểm từng lượt (`run_totals`)
    - Độ lệch chuẩn tổng điểm 3 lượt (`total_score_sd`) và SD trung bình theo commit (`mean_commit_sd`)
    - Tỷ lệ trùng khớp nhóm công việc tuyệt đối cả 3 lượt (`exact_category_agreement_pct`)
      và trùng khớp theo từng cặp lượt (`pairwise_category_agreement_pct`)
    - Sai lệch điểm trung bình MAE (`mae_around_mean` và `pairwise_mae`)
    """
    num_runs = len(repeat_evaluations)
    num_commits = len(selected_commits)
    if num_runs == 0 or num_commits == 0:
        return {
            "num_commits": num_commits,
            "num_runs": num_runs,
            "run_totals": [],
            "total_score_sd": 0.0,
            "mean_commit_sd": 0.0,
            "exact_category_agreement_pct": 0.0,
            "pairwise_category_agreement_pct": 0.0,
            "mae_around_mean": 0.0,
            "pairwise_mae": 0.0,
            "per_commit_rows": [],
        }

    run_totals: list[float] = [0.0] * num_runs
    per_commit_rows: list[dict[str, Any]] = []
    exact_cat_matches = 0
    pair_cat_matches = 0
    total_cat_pairs = 0
    abs_devs_from_mean: list[float] = []
    pairwise_abs_diffs: list[float] = []
    commit_sds: list[float] = []

    for c_idx, commit in enumerate(selected_commits):
        scores_across_runs: list[float] = []
        cats_across_runs: list[str] = []

        for r_idx in range(num_runs):
            ev = repeat_evaluations[r_idx][c_idx]
            _, c_score = compute_commit_score(ev, w_type_map=w_type_map)
            scores_across_runs.append(c_score)
            cats_across_runs.append(ev.category)
            run_totals[r_idx] += c_score

        mean_score = sum(scores_across_runs) / num_runs
        c_sd = statistics.stdev(scores_across_runs) if num_runs > 1 else 0.0
        commit_sds.append(c_sd)
        c_mae = sum(abs(s - mean_score) for s in scores_across_runs) / num_runs
        abs_devs_from_mean.extend(abs(s - mean_score) for s in scores_across_runs)

        for i in range(num_runs):
            for j in range(i + 1, num_runs):
                total_cat_pairs += 1
                if cats_across_runs[i] == cats_across_runs[j]:
                    pair_cat_matches += 1
                pairwise_abs_diffs.append(abs(scores_across_runs[i] - scores_across_runs[j]))

        is_exact_cat = len(set(cats_across_runs)) == 1
        if is_exact_cat:
            exact_cat_matches += 1

        per_commit_rows.append(
            {
                "sha": commit.sha,
                "message": commit.message.splitlines()[0] if commit.message else "",
                "scores": [round(s, 4) for s in scores_across_runs],
                "categories": cats_across_runs,
                "mean_score": round(mean_score, 4),
                "sd": round(c_sd, 4),
                "mae": round(c_mae, 4),
                "exact_category_match": is_exact_cat,
            }
        )

    run_totals_rounded = [round(t, 4) for t in run_totals]
    total_score_sd = round(statistics.stdev(run_totals), 4) if num_runs > 1 else 0.0
    mean_commit_sd = round(sum(commit_sds) / num_commits, 4)
    exact_cat_pct = round(exact_cat_matches / num_commits * 100.0, 2)
    pairwise_cat_pct = round((pair_cat_matches / total_cat_pairs * 100.0) if total_cat_pairs > 0 else 0.0, 2)
    mae_around_mean = round(sum(abs_devs_from_mean) / len(abs_devs_from_mean), 4)
    pairwise_mae = round(
        (sum(pairwise_abs_diffs) / len(pairwise_abs_diffs)) if pairwise_abs_diffs else 0.0,
        4,
    )

    return {
        "num_commits": num_commits,
        "num_runs": num_runs,
        "run_totals": run_totals_rounded,
        "total_score_sd": total_score_sd,
        "mean_commit_sd": mean_commit_sd,
        "exact_category_agreement_pct": exact_cat_pct,
        "pairwise_category_agreement_pct": pairwise_cat_pct,
        "mae_around_mean": mae_around_mean,
        "pairwise_mae": pairwise_mae,
        "per_commit_rows": per_commit_rows,
    }


def compute_tn03_metrics(
    cleaned_commits: Sequence[CleanedCommit],
    evaluations: Sequence[CommitEvaluation],
    defense_sets: Sequence[DefenseQuestionSet],
    top_commits_map: dict[str, list[Any]],
) -> dict[str, Any]:
    """Tính toán bộ chỉ số TN-03: lọc nhiễu, Tool Calling và kiểm chứng câu hỏi phản biện."""
    raw_chars = sum(c.raw_char_count for c in cleaned_commits)
    cleaned_chars = sum(c.cleaned_char_count for c in cleaned_commits)
    cleaned_patch_chars = sum(
        len(fc.patch or "")
        for c in cleaned_commits
        for fc in parse_filtered_diff_files(c.filtered_diff)
    )
    # Fallback nếu filtered_diff không có header === FILE: === (ví dụ dữ liệu test tổng hợp)
    if cleaned_chars > 0 and cleaned_patch_chars == 0:
        cleaned_patch_chars = cleaned_chars
    noise_reduction_pct = (
        round((1.0 - cleaned_patch_chars / raw_chars) * 100.0, 2)
        if raw_chars > 0
        else 0.0
    )

    empty_commits = sum(1 for c in cleaned_commits if c.is_empty_after_filter)
    map_reduce_commits = sum(1 for c in cleaned_commits if c.needs_map_reduce)
    direct_commits = len(cleaned_commits) - empty_commits - map_reduce_commits

    total_tool_calls = sum(e.tool_calls_used for e in evaluations)
    commits_using_tool = [
        {
            "sha": c.sha,
            "author": c.author_normalized,
            "tool_calls_used": e.tool_calls_used,
            "category": e.category,
        }
        for c, e in zip(cleaned_commits, evaluations)
        if e.tool_calls_used > 0
    ]

    total_questions = 0
    valid_questions = 0
    total_verification_retries = 0
    authors_triggered_retry = 0

    for qset in defense_sets:
        total_verification_retries += qset.verification_retries
        if qset.verification_retries > 0:
            authors_triggered_retry += 1
        top_commits = top_commits_map.get(qset.author, [])
        for q in qset.defense_questions:
            total_questions += 1
            single_qset = DefenseQuestionSet(
                author=qset.author,
                defense_questions=[q],
                verification_retries=qset.verification_retries,
            )
            if not verify_defense_questions(single_qset, top_commits):
                valid_questions += 1

    accurate_ref_pct = round(
        (valid_questions / total_questions * 100.0) if total_questions > 0 else 0.0,
        2,
    )

    return {
        "total_commits": len(cleaned_commits),
        "raw_char_count": raw_chars,
        "cleaned_char_count": cleaned_chars,
        "cleaned_patch_chars": cleaned_patch_chars,
        "noise_reduction_pct": noise_reduction_pct,
        "empty_commits": empty_commits,
        "direct_commits": direct_commits,
        "map_reduce_commits": map_reduce_commits,
        "total_tool_calls": total_tool_calls,
        "commits_using_tool_count": len(commits_using_tool),
        "commits_using_tool": commits_using_tool,
        "authors_with_questions": sum(1 for q in defense_sets if q.defense_questions),
        "total_questions": total_questions,
        "valid_questions": valid_questions,
        "accurate_reference_pct": accurate_ref_pct,
        "total_verification_retries": total_verification_retries,
        "authors_triggered_retry": authors_triggered_retry,
    }


def _pick_sample_question_set(
    defense_sets: Sequence[DefenseQuestionSet],
) -> Optional[DefenseQuestionSet]:
    """Chọn 1 bộ 3 câu hỏi đầy đủ tiêu biểu để trình bày làm Hình 4.2."""
    complete_sets = [q for q in defense_sets if len(q.defense_questions) >= 3]
    if complete_sets:
        return complete_sets[0]
    non_empty = [q for q in defense_sets if q.defense_questions]
    return non_empty[0] if non_empty else None


def render_chapter4_evidence(
    repo_url: str,
    owner: str,
    repo: str,
    branch: Optional[str],
    model_used: str,
    scoring_result: ScoringResult,
    tn02_metrics: dict[str, Any],
    tn03_metrics: dict[str, Any],
    defense_sets: Sequence[DefenseQuestionSet],
    top_commits_map: dict[str, list[Any]],
) -> str:
    """Tạo nội dung tài liệu `outputs/CHAPTER4_EVIDENCE.md` với đầy đủ Bảng 4.3, 4.4, 4.5 và Hình 4.2."""
    commit_lookup = {sc.commit.sha: sc for sc in scoring_result.scored_commits}
    lines: list[str] = [
        "# Bằng Chứng Thực Nghiệm Chương 4",
        "",
        "## Thông Tin Môi Trường Thực Nghiệm",
        f"- **Repository:** `{owner}/{repo}` ({repo_url})",
        f"- **Nhánh:** `{branch or 'default'}`",
        f"- **Model AI sử dụng:** `{model_used}`",
        f"- **Thời điểm chạy (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Tổng số commit phân tích:** `{scoring_result.total_commits}`",
        "",
        "---",
        "",
        "## Kịch Bản TN-01: So Sánh Điểm AI Với LOC & Số Commit",
        "",
        "### Bảng 4.3: Đối Chiếu Đóng Góp Cá Nhân Theo Số Commit, LOC Và Điểm AI",
        "",
        "| Thành viên | Số Commit (%) | Tổng LOC +/- (%) | Tổng điểm AI | Tỷ lệ AI (%) | Loại việc chủ yếu |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for c in scoring_result.author_contributions:
        dominant = _get_dominant_category(c.category_counts, c.commit_count)
        lines.append(
            f"| `{c.author}` | {c.commit_count} ({c.commit_pct:.2f}%) | "
            f"{c.total_loc:,} (`+{c.total_additions}/-{c.total_deletions}`, {c.loc_pct:.2f}%) | "
            f"**{c.total_score:.2f}** | **{c.ai_score_pct:.2f}%** | {dominant} |"
        )

    lines.extend(["", "### Phân Tích 2 Commit Ngoại Lai (Outliers) Tiêu Biểu", ""])

    outliers = scoring_result.outliers
    for label, outlier in (
        ("Ngoại lai 1 — LOC rất lớn nhưng điểm AI thấp", outliers.high_loc_low_score),
        ("Ngoại lai 2 — LOC nhỏ nhưng điểm AI cao", outliers.low_loc_high_score),
    ):
        lines.append(f"#### {label}")
        if outlier is None:
            lines.append("- *Không phát hiện commit ngoại lai phù hợp ở nhóm này.*")
            lines.append("")
            continue
        sc_obj = commit_lookup.get(outlier.sha)
        cleaned_chars = sc_obj.commit.cleaned_char_count if sc_obj else 0
        raw_chars = sc_obj.commit.raw_char_count if sc_obj else 0
        lines.extend(
            [
                f"- **SHA rút gọn:** `{outlier.sha[:7]}` (đầy đủ: `{outlier.sha}`)",
                f"- **Tác giả:** `{outlier.author}` | **Phân loại:** `{outlier.category}`",
                f"- **LOC gốc:** `{outlier.loc}` | **Số ký tự sau lọc:** `{cleaned_chars:,}` (trước lọc: `{raw_chars:,}`)",
                f"- **Điểm AI (`CommitScore`):** `{outlier.commit_score:.2f}`",
                f"- **Lý do (`reasoning`):** {outlier.reasoning}",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            f"## Kịch Bản TN-02: Kiểm Tra Độ Ổn Định Khi Chấm Lặp ({tn02_metrics['num_commits']} Commit x {tn02_metrics['num_runs']} Lượt, `use_cache=False`, `temperature=0.0`)",
            "",
            "### Bảng 4.4: Tổng Hợp Độ Ổn Định Qua 3 Lượt Chấm Độc Lập",
            "",
            "| Chỉ số đánh giá | Giá trị đo được |",
            "|---|---|",
        ]
    )

    totals = tn02_metrics["run_totals"]
    t1 = f"{totals[0]:.2f}" if len(totals) > 0 else "N/A"
    t2 = f"{totals[1]:.2f}" if len(totals) > 1 else "N/A"
    t3 = f"{totals[2]:.2f}" if len(totals) > 2 else "N/A"

    lines.extend(
        [
            f"| Tổng điểm Lượt 1 | **{t1}** |",
            f"| Tổng điểm Lượt 2 | **{t2}** |",
            f"| Tổng điểm Lượt 3 | **{t3}** |",
            f"| Độ lệch chuẩn tổng điểm 3 lượt (SD) | `{tn02_metrics['total_score_sd']:.4f}` (SD trung bình mỗi commit: `{tn02_metrics['mean_commit_sd']:.4f}`) |",
            f"| Tỷ lệ trùng khớp nhóm công việc (%) | **{tn02_metrics['exact_category_agreement_pct']:.2f}%** tuyệt đối 3/3 lượt (theo cặp: `{tn02_metrics['pairwise_category_agreement_pct']:.2f}%`) |",
            f"| Sai lệch điểm trung bình (MAE) | `{tn02_metrics['mae_around_mean']:.4f}` so với trung bình commit (MAE theo cặp: `{tn02_metrics['pairwise_mae']:.4f}`) |",
            "",
            "#### Chi Tiết 10 Commit Thực Nghiệm TN-02",
            "",
            "| # | SHA | Lượt 1 | Lượt 2 | Lượt 3 | SD | MAE | Trùng nhóm | Thông điệp |",
            "|---:|---|---|---|---|---:|---:|---|---|",
        ]
    )

    for idx, row in enumerate(tn02_metrics["per_commit_rows"], start=1):
        r1 = f"`{row['categories'][0]}` ({row['scores'][0]:.2f})"
        r2 = f"`{row['categories'][1]}` ({row['scores'][1]:.2f})" if len(row["scores"]) > 1 else "N/A"
        r3 = f"`{row['categories'][2]}` ({row['scores'][2]:.2f})" if len(row["scores"]) > 2 else "N/A"
        match_str = "Khớp 3/3" if row["exact_category_match"] else "Lệch"
        lines.append(
            f"| {idx} | `{row['sha'][:7]}` | {r1} | {r2} | {r3} | "
            f"{row['sd']:.4f} | {row['mae']:.4f} | {match_str} | {_escape_md_cell(row['message'], 50)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Kịch Bản TN-03: Kiểm Tra Lọc Nhiễu, Tool Calling & Câu Hỏi Phản Biện",
            "",
            "### Bảng 4.5: Thống Kê Hiệu Quả Lọc Nhiễu, Gọi Công Cụ Và Kiểm Chứng Câu Hỏi",
            "",
            "| Hạng mục kiểm thử | Giá trị thực nghiệm |",
            "|---|---|",
            f"| Tổng ký tự diff trước lọc | `{tn03_metrics['raw_char_count']:,}` ký tự |",
            f"| Tổng ký tự diff sau lọc 3 lớp | `{tn03_metrics['cleaned_patch_chars']:,}` ký tự (gồm tiêu đề tệp: `{tn03_metrics['cleaned_char_count']:,}`) |",
            f"| Tỷ lệ dung lượng rác cắt giảm | **{tn03_metrics['noise_reduction_pct']:.2f}%** |",
            f"| Phân luồng commit (Rỗng 0-token / Trực tiếp / Map-Reduce) | `{tn03_metrics['empty_commits']}` / `{tn03_metrics['direct_commits']}` / `{tn03_metrics['map_reduce_commits']}` |",
            f"| Tổng số lượt Agent 1 gọi Tool `read_file_context` | **{tn03_metrics['total_tool_calls']}** lượt (trên `{tn03_metrics['commits_using_tool_count']}` commit) |",
            f"| Số vòng tự kiểm tra (Self-Check) đã kích hoạt sửa lỗi | **{tn03_metrics['total_verification_retries']}** vòng (ở `{tn03_metrics['authors_triggered_retry']}` thành viên) |",
            f"| Tỷ lệ câu hỏi trích dẫn đúng tên file/hàm thật sau cùng | **{tn03_metrics['accurate_reference_pct']:.2f}%** (`{tn03_metrics['valid_questions']}/{tn03_metrics['total_questions']}` câu hỏi) |",
            "",
            "### Hình 4.2 (Mẫu): Bộ 3 Câu Hỏi Phản Biện Đầy Đủ Của Một Thành Viên",
            "",
        ]
    )

    sample_qset = _pick_sample_question_set(defense_sets)
    if sample_qset is None:
        lines.append("*Không có bộ câu hỏi phản biện nào được sinh (không có commit đạt điều kiện `technical_complexity >= 3`).*")
    else:
        top_shas = [sc.commit.sha[:7] for sc in top_commits_map.get(sample_qset.author, [])]
        lines.extend(
            [
                f"- **Thành viên minh họa:** `{sample_qset.author}`",
                f"- **Top commit căn cứ:** {', '.join(f'`{s}`' for s in top_shas) or '(không có)'}",
                f"- **Số vòng tự kiểm tra sửa lỗi (`verification_retries`):** `{sample_qset.verification_retries}`",
                "",
            ]
        )
        for idx, q in enumerate(sample_qset.defense_questions, start=1):
            lvl_label = QUESTION_LEVEL_LABELS.get(q.question_level, q.question_level)
            lines.extend(
                [
                    f"#### Câu {idx}: {lvl_label}",
                    f"- **Commit SHA:** `{q.commit_sha}` (`{q.commit_sha[:7]}`)",
                    f"- **Tệp tham chiếu (`file_reference`):** `{q.file_reference}`",
                    f"- **Ký hiệu tham chiếu (`symbol_reference`):** `{q.symbol_reference}`",
                    f"- **Câu hỏi:** {q.question}",
                    "- **Gợi ý ý trả lời kỳ vọng (`expected_answer_points`):**",
                ]
            )
            for pt in q.expected_answer_points:
                lines.append(f"  - {pt}")
            lines.append("")

    return "\n".join(lines)


def run_experiments(
    url: str,
    branch: Optional[str] = None,
    max_commits: int = 35,
    config_path: str = "config.yaml",
    model: str = DEFAULT_MODEL,
    output_path: str = str(DEFAULT_EVIDENCE_PATH),
) -> Path:
    """Chạy tuần tự 3 kịch bản thực nghiệm TN-01, TN-02, TN-03 và ghi `outputs/CHAPTER4_EVIDENCE.md`."""
    load_dotenv()
    owner, repo = parse_github_url(url)
    config = load_config(config_path)
    w_type_map = resolve_w_type(config_path=config_path)
    top_k = int(config.get("top_k_commits", DEFAULT_TOP_K_COMMITS))

    print(f"=== CHẠY THỰC NGHIỆM CHƯƠNG 4 TRÊN {owner}/{repo} (max_commits={max_commits}) ===")

    # Thu thập & tiền xử lý dữ liệu dùng chung cho cả 3 kịch bản
    raw_commits = fetch_commits(
        url=url,
        branch=branch,
        max_commits=max_commits,
        config_path=config_path,
    )
    cleaned_commits = preprocess_commits(raw_commits, config_path=config_path)
    if not cleaned_commits:
        raise RuntimeError("Không thu thập được commit hợp lệ nào để chạy thực nghiệm.")

    out_file = Path(output_path)
    cache_dir = out_file.parent / "cache"
    agents = CommitAnalyzerAgents(model=model, cache_dir=cache_dir)

    # --- TN-01 ---
    print("\n--- [TN-01] Chạy toàn bộ pipeline chấm điểm & đối chiếu LOC ---")
    evaluations = agents.evaluate_commits(
        cleaned_commits=cleaned_commits,
        owner=owner,
        repo=repo,
        use_cache=True,
    )
    scoring_result = score_and_aggregate(
        cleaned_commits=cleaned_commits,
        evaluations=evaluations,
        config_path=config_path,
    )

    # --- TN-02 ---
    selected_10 = select_tn02_commits(cleaned_commits, evaluations, limit=TN02_COMMIT_COUNT)
    print(
        f"\n--- [TN-02] Chấm lặp {TN02_REPEAT_RUNS} lượt độc lập trên {len(selected_10)} commit (use_cache=False) ---"
    )
    repeat_runs: list[list[CommitEvaluation]] = []
    for run_idx in range(1, TN02_REPEAT_RUNS + 1):
        print(f"  > Đang chạy TN-02 Lượt {run_idx}/{TN02_REPEAT_RUNS}...")
        run_evals = agents.evaluate_commits(
            cleaned_commits=selected_10,
            owner=owner,
            repo=repo,
            use_cache=False,
        )
        repeat_runs.append(run_evals)

    tn02_metrics = compute_tn02_metrics(selected_10, repeat_runs, w_type_map=w_type_map)

    # --- TN-03 ---
    print("\n--- [TN-03] Sinh câu hỏi phản biện & thống kê lọc nhiễu / Tool Calling / Self-Check ---")
    defense_sets: list[DefenseQuestionSet] = []
    top_commits_map: dict[str, list[Any]] = {}
    for contrib in scoring_result.author_contributions:
        top_commits = select_top_commits_for_defense(
            scoring_result.scored_commits,
            author=contrib.author,
            top_k=top_k,
        )
        top_commits_map[contrib.author] = top_commits
        qset = agents.generate_defense_questions(author=contrib.author, top_commits=top_commits)
        defense_sets.append(qset)

    tn03_metrics = compute_tn03_metrics(
        cleaned_commits=cleaned_commits,
        evaluations=evaluations,
        defense_sets=defense_sets,
        top_commits_map=top_commits_map,
    )

    markdown_content = render_chapter4_evidence(
        repo_url=url,
        owner=owner,
        repo=repo,
        branch=branch,
        model_used=agents.active_model,
        scoring_result=scoring_result,
        tn02_metrics=tn02_metrics,
        tn03_metrics=tn03_metrics,
        defense_sets=defense_sets,
        top_commits_map=top_commits_map,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        f.write(markdown_content)

    print(f"\n=== HOÀN TẤT THỰC NGHIỆM! Đã xuất toàn bộ bảng số liệu ra: {out_file} ===")
    print(markdown_content)
    return out_file


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("google_genai.models").setLevel(logging.WARNING)

    args = parse_args()
    if not args.url or args.url == "<LINK_REPO_CUA_BAN>":
        print(
            "[Lỗi] Chưa cấu hình URL repository thực nghiệm. "
            "Vui lòng truyền `--url <GITHUB_REPO_URL>` hoặc cập nhật `DEFAULT_REPO_URL` trong run_experiments.py.",
            file=sys.stderr,
        )
        sys.exit(2)

    run_experiments(
        url=args.url,
        branch=args.branch,
        max_commits=args.max_commits,
        config_path=args.config,
        model=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
