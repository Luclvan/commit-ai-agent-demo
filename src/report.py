"""Tầng 5 (Report): Xuất báo cáo đánh giá tổng hợp ra outputs/report.json và outputs/report.md."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from src.models import DefenseCriteria, DefenseQuestionSet, EvaluationCriteria
from src.scorer import OutlierCommit, ScoringResult, normalize_score_weights

QUESTION_LEVEL_LABELS: dict[str, str] = {
    "Hieu_Logic": "Mức 1 — Hiểu Logic (Hieu_Logic)",
    "Ly_Do_Thiet_Ke": "Mức 2 — Lý Do Thiết Kế (Ly_Do_Thiet_Ke)",
    "Tinh_Huong_Loi": "Mức 3 — Tình Huống Lỗi (Tinh_Huong_Loi)",
}


def _escape_md_cell(text: str, max_len: int = 80) -> str:
    """Làm sạch ký tự xuống dòng và dấu '|' để không vỡ bảng Markdown."""
    single_line = " ".join((text or "").splitlines()).strip()
    escaped = single_line.replace("|", "\\|")
    if len(escaped) > max_len:
        return escaped[: max_len - 3] + "..."
    return escaped


def _format_outlier_section(title: str, outlier: Optional[OutlierCommit]) -> list[str]:
    """Định dạng phần trình bày cho một commit ngoại lai trong Markdown."""
    lines = [f"### {title}"]
    if outlier is None:
        lines.append("- *Không phát hiện commit ngoại lai rõ rệt ở nhóm này.*")
        lines.append("")
        return lines

    lines.extend(
        [
            f"- **Commit SHA:** `{outlier.sha}` (`{outlier.sha[:7]}`)",
            f"- **Tác giả:** `{outlier.author}` | **Phân loại:** `{outlier.category}`",
            f"- **Chỉ số đối chiếu:** LOC = `{outlier.loc}` | CommitScore = `{outlier.commit_score:.2f}`",
            f"- **Thông điệp commit:** {_escape_md_cell(outlier.message, max_len=140) or '(trống)'}",
            f"- **Nhận định thống kê:** {outlier.explanation}",
            f"- **Tệp liên quan:** {', '.join(f'`{f}`' for f in outlier.valid_files) or '(đã bị lọc hết)'}",
            f"- **Lập luận của AI:** {outlier.reasoning}",
            "",
        ]
    )
    return lines


def _format_criteria_summary(meta: dict[str, Any]) -> list[str]:
    """Định dạng phần tóm tắt tiêu chí tùy chỉnh của giảng viên (nếu có) trong Markdown."""
    eval_criteria = meta.get("evaluation_criteria")
    def_criteria = meta.get("defense_criteria")
    if not eval_criteria and not def_criteria:
        return []

    lines: list[str] = ["### Tiêu Chí Tùy Chỉnh Đã Áp Dụng"]
    if isinstance(eval_criteria, dict):
        allowed = eval_criteria.get("allowed_categories") or []
        allowed_str = ", ".join(f"`{c}`" for c in allowed) if allowed else "(không có)"
        norm_weights = normalize_score_weights(eval_criteria.get("score_weights"))
        weights_str = (
            f"Tech={norm_weights['technical_complexity']:.2f}, "
            f"Arch={norm_weights['architectural_impact']:.2f}, "
            f"Qual={norm_weights['code_quality']:.2f}"
        )
        lines.append(f"- **Nhóm commit tính điểm (`allowed_categories`):** {allowed_str}")
        lines.append(f"- **Trọng số thành phần (đã chuẩn hóa):** `{weights_str}`")
        if eval_criteria.get("w_type"):
            w_pairs = ", ".join(f"`{k}={v}`" for k, v in eval_criteria["w_type"].items())
            lines.append(f"- **Trọng số loại commit (`W_type`):** {w_pairs}")
        custom_rubric = str(eval_criteria.get("custom_rubric") or "").strip()
        if custom_rubric:
            lines.append(
                f"- **Tiêu chí bổ sung (`custom_rubric`):** {_escape_md_cell(custom_rubric, max_len=200)}"
            )

    if isinstance(def_criteria, dict):
        q_count = def_criteria.get("questions_per_author", 3)
        q_levels = def_criteria.get("question_levels") or []
        levels_str = ", ".join(f"`{lvl}`" for lvl in q_levels) if q_levels else "(mặc định)"
        target_cats = def_criteria.get("target_categories") or []
        cats_str = ", ".join(f"`{c}`" for c in target_cats) if target_cats else "(không có)"
        lines.append(
            f"- **Câu hỏi phản biện (`questions_per_author`):** `{q_count}` câu/thành viên | "
            f"**Cấp độ:** {levels_str}"
        )
        lines.append(f"- **Nhóm commit đặt câu hỏi (`target_categories`):** {cats_str}")
        focus_paths = [str(p).strip() for p in (def_criteria.get("focus_paths") or []) if str(p).strip()]
        if focus_paths:
            lines.append(
                f"- **Đường dẫn ưu tiên (`focus_paths`):** {', '.join(f'`{p}`' for p in focus_paths)}"
            )
        focus_topic = str(def_criteria.get("focus_topic") or "").strip()
        if focus_topic:
            lines.append(
                f"- **Trọng tâm câu hỏi (`focus_topic`):** {_escape_md_cell(focus_topic, max_len=200)}"
            )

    lines.append("")
    return lines


def build_report_payload(
    repo_url: str,
    owner: str,
    repo: str,
    branch: Optional[str],
    model_used: str,
    scoring_result: ScoringResult,
    defense_question_sets: Sequence[DefenseQuestionSet],
    top_commits_by_author: Optional[dict[str, list[str]]] = None,
    evaluation_criteria: Optional[EvaluationCriteria] = None,
    defense_criteria: Optional[DefenseCriteria] = None,
) -> dict[str, Any]:
    """Xây dựng cấu trúc JSON chuẩn cho `outputs/report.json`."""
    total_verification_retries = sum(q.verification_retries for q in defense_question_sets)
    empty_commits_count = sum(1 for sc in scoring_result.scored_commits if sc.commit.is_empty_after_filter)
    map_reduce_count = sum(1 for sc in scoring_result.scored_commits if sc.commit.needs_map_reduce)
    total_raw_chars = sum(sc.commit.raw_char_count for sc in scoring_result.scored_commits)
    total_cleaned_chars = sum(sc.commit.cleaned_char_count for sc in scoring_result.scored_commits)
    reduction_pct = (
        round((1.0 - total_cleaned_chars / total_raw_chars) * 100.0, 2)
        if total_raw_chars > 0
        else 0.0
    )

    metadata: dict[str, Any] = {
        "repo_url": repo_url,
        "owner": owner,
        "repo": repo,
        "branch": branch or "default",
        "model_used": model_used,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if evaluation_criteria is not None:
        metadata["evaluation_criteria"] = evaluation_criteria.model_dump()
    if defense_criteria is not None:
        metadata["defense_criteria"] = defense_criteria.model_dump()

    return {
        "metadata": metadata,
        "summary": {
            "total_commits": scoring_result.total_commits,
            "empty_after_filter_commits": empty_commits_count,
            "map_reduce_commits": map_reduce_count,
            "raw_diff_chars": total_raw_chars,
            "cleaned_diff_chars": total_cleaned_chars,
            "noise_reduction_pct": reduction_pct,
            "total_loc": scoring_result.total_loc,
            "total_ai_score": scoring_result.total_ai_score,
            "total_tool_calls": scoring_result.total_tool_calls,
            "total_verification_retries": total_verification_retries,
        },
        "author_contributions": [c.model_dump() for c in scoring_result.author_contributions],
        "outliers": scoring_result.outliers.model_dump(),
        "top_commits_for_defense": top_commits_by_author or {},
        "defense_questions": [q.model_dump() for q in defense_question_sets],
        "commits": [
            {
                "sha": sc.commit.sha,
                "author_raw": sc.commit.author_raw,
                "author_normalized": sc.commit.author_normalized,
                "date": sc.commit.date,
                "message": sc.commit.message,
                "total_additions": sc.commit.total_additions,
                "total_deletions": sc.commit.total_deletions,
                "loc": sc.loc,
                "valid_files": sc.commit.valid_files,
                "skipped_files": sc.commit.skipped_files,
                "truncated_patch_files": sc.commit.truncated_patch_files,
                "raw_char_count": sc.commit.raw_char_count,
                "cleaned_char_count": sc.commit.cleaned_char_count,
                "is_empty_after_filter": sc.commit.is_empty_after_filter,
                "needs_map_reduce": sc.commit.needs_map_reduce,
                "evaluation": sc.evaluation.model_dump(),
                "weight": sc.weight,
                "commit_score": sc.commit_score,
                "included_in_scoring": sc.included_in_scoring,
            }
            for sc in scoring_result.scored_commits
        ],
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Biên dịch payload báo cáo sang tài liệu Markdown tiếng Việt gọn đẹp."""
    meta = payload["metadata"]
    summary = payload["summary"]
    contributions = payload["author_contributions"]
    outliers = payload["outliers"]
    defense_sets = payload["defense_questions"]
    top_map = payload.get("top_commits_for_defense") or {}
    commits = payload["commits"]

    lines: list[str] = [
        "# Báo Cáo Phân Tích Lịch Sử Commit & Câu Hỏi Phản Biện Mã Nguồn",
        "",
        "## 1. Thông Tin Tổng Quan",
        f"- **Repository:** `{meta['owner']}/{meta['repo']}` ({meta['repo_url']})",
        f"- **Nhánh phân tích:** `{meta['branch']}`",
        f"- **Model AI sử dụng:** `{meta['model_used']}`",
        f"- **Thời điểm tạo báo cáo (UTC):** `{meta['generated_at']}`",
        f"- **Tổng số commit phân tích:** `{summary['total_commits']}` "
        f"(Rỗng sau lọc 0-token: `{summary['empty_after_filter_commits']}` | Map-Reduce: `{summary['map_reduce_commits']}`)",
        f"- **Hiệu quả lọc nhiễu diff:** `{summary['raw_diff_chars']:,}` → `{summary['cleaned_diff_chars']:,}` ký tự "
        f"(giảm `{summary['noise_reduction_pct']:.2f}%`)",
        f"- **Tổng số lượt Agent gọi Tool đọc tệp gốc (`read_file_context`):** `{summary['total_tool_calls']}`",
        f"- **Tổng số vòng Agent tự kiểm tra & sửa lỗi câu hỏi (`verification_retries`):** `{summary['total_verification_retries']}`",
        "",
    ]

    lines.extend(_format_criteria_summary(meta))

    lines.extend(
        [
            "## 2. Bảng Đối Chiếu Đóng Góp: % Số Commit vs % Tổng LOC vs % Điểm AI",
            "",
            "| Thành viên | Số Commit | % Commit | Tổng LOC (+ / -) | % LOC | Điểm AI (`TotalScore`) | % Điểm AI | Chênh lệch (`%AI - %LOC`) | Lượt Tool |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for item in contributions:
        diff_sign = "+" if item["ai_vs_loc_diff_pct"] > 0 else ""
        lines.append(
            f"| `{item['author']}` | {item['commit_count']} | {item['commit_pct']:.2f}% | "
            f"{item['total_loc']:,} (`+{item['total_additions']}/-{item['total_deletions']}`) | "
            f"{item['loc_pct']:.2f}% | **{item['total_score']:.2f}** | **{item['ai_score_pct']:.2f}%** | "
            f"{diff_sign}{item['ai_vs_loc_diff_pct']:.2f}% | {item['tool_calls_used']} |"
        )

    lines.extend(["", "### Phân Bố Loại Commit Theo Thành Viên", ""])
    lines.append("| Thành viên | `feat` | `fix` | `refactor` | `test` | `docs_chore` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for item in contributions:
        cats = item.get("category_counts") or {}
        lines.append(
            f"| `{item['author']}` | {cats.get('feat', 0)} | {cats.get('fix', 0)} | "
            f"{cats.get('refactor', 0)} | {cats.get('test', 0)} | {cats.get('docs_chore', 0)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Phát Hiện 2 Dạng Commit Ngoại Lai (Outliers)",
            f"- *Trung vị toàn repo:* `LOC = {outliers.get('median_loc', 0)}` | "
            f"`CommitScore = {outliers.get('median_commit_score', 0):.2f}`",
            "",
        ]
    )

    high_low = outliers.get("high_loc_low_score")
    low_high = outliers.get("low_loc_high_score")
    lines.extend(
        _format_outlier_section(
            "Dạng 1: Commit có LOC rất lớn nhưng điểm AI thấp",
            OutlierCommit.model_validate(high_low) if high_low else None,
        )
    )
    lines.extend(
        _format_outlier_section(
            "Dạng 2: Commit có LOC nhỏ nhưng điểm AI cao",
            OutlierCommit.model_validate(low_high) if low_high else None,
        )
    )

    lines.extend(["## 4. Bộ Câu Hỏi Phản Biện Theo Từng Thành Viên", ""])
    contrib_by_author = {c["author"]: c for c in contributions}

    if not defense_sets:
        lines.append("*Chưa có bộ câu hỏi phản biện nào được tạo.*")
        lines.append("")
    else:
        for qset in defense_sets:
            author = qset["author"]
            c_info = contrib_by_author.get(author, {})
            top_shas = top_map.get(author, [])
            lines.append(f"### Thành viên: `{author}`")
            if c_info:
                lines.append(
                    f"- **Tổng điểm AI:** `{c_info.get('total_score', 0):.2f}` "
                    f"(`{c_info.get('ai_score_pct', 0):.2f}%`) | "
                    f"**Số vòng tự kiểm tra sửa lỗi (`verification_retries`):** `{qset['verification_retries']}`"
                )
            else:
                lines.append(
                    f"- **Số vòng tự kiểm tra sửa lỗi (`verification_retries`):** `{qset['verification_retries']}`"
                )

            if top_shas:
                lines.append(
                    f"- **Top commit căn cứ:** {', '.join(f'`{s[:7]}`' for s in top_shas)}"
                )

            questions = qset.get("defense_questions") or []
            if not questions:
                def_criteria = meta.get("defense_criteria")
                if isinstance(def_criteria, dict):
                    target_cats = def_criteria.get("target_categories") or []
                    cats_fmt = ", ".join(f"`{c}`" for c in target_cats) if target_cats else "(không có)"
                    lines.append(
                        f"- *Không có commit hợp lệ thuộc nhóm {cats_fmt} để sinh câu hỏi.*"
                    )
                else:
                    lines.append(
                        "- *Không có commit thuộc nhóm `feat`/`fix`/`refactor` đạt `technical_complexity >= 3` để sinh câu hỏi.*"
                    )
                lines.append("")
                continue

            lines.append("")
            for idx, q in enumerate(questions, start=1):
                level_title = QUESTION_LEVEL_LABELS.get(q["question_level"], q["question_level"])
                lines.extend(
                    [
                        f"#### Câu {idx}: {level_title}",
                        f"- **Tham chiếu:** Commit `{q['commit_sha'][:7]}` (`{q['commit_sha']}`) | "
                        f"Tệp `{q['file_reference']}` | Ký hiệu `{q['symbol_reference']}`",
                        f"- **Câu hỏi:** {q['question']}",
                        "- **Ý gợi ý đáp án:**",
                    ]
                )
                for pt in q.get("expected_answer_points") or []:
                    lines.append(f"  - {pt}")
                lines.append("")

    lines.extend(
        [
            "## 5. Chi Tiết Chấm Điểm Từng Commit",
            "",
            "| SHA | Tác giả | Phân loại | Điểm (`Tech/Arch/Qual`) | `CommitScore` | LOC | Tool | Luồng xử lý | Thông điệp |",
            "|---|---|---|---:|---:|---:|---:|---|---|",
        ]
    )

    for c in commits:
        ev = c["evaluation"]
        sc = ev["scores"]
        if c["is_empty_after_filter"]:
            route_label = "Rỗng (0-token)"
        elif c["needs_map_reduce"]:
            route_label = "Map-Reduce"
        else:
            route_label = "Trực tiếp"

        msg_first_line = _escape_md_cell(c["message"].splitlines()[0] if c["message"] else "", max_len=65)
        score_cell = (
            f"**{c['commit_score']:.2f}**"
            if c.get("included_in_scoring", True)
            else f"**{c['commit_score']:.2f}** (Loại)"
        )
        lines.append(
            f"| `{c['sha'][:7]}` | `{c['author_normalized']}` | `{ev['category']}` | "
            f"`{sc['technical_complexity']}/{sc['architectural_impact']}/{sc['code_quality']}` | "
            f"{score_cell} | {c['loc']} | {ev['tool_calls_used']} | "
            f"{route_label} | {msg_first_line} |"
        )

    lines.append("")
    return "\n".join(lines)


def export_reports(
    repo_url: str,
    owner: str,
    repo: str,
    branch: Optional[str],
    model_used: str,
    scoring_result: ScoringResult,
    defense_question_sets: Sequence[DefenseQuestionSet],
    top_commits_by_author: Optional[dict[str, list[str]]] = None,
    output_dir: Union[str, Path] = "outputs",
    evaluation_criteria: Optional[EvaluationCriteria] = None,
    defense_criteria: Optional[DefenseCriteria] = None,
) -> tuple[Path, Path]:
    """Xuất đồng thời `report.json` và `report.md` vào thư mục đầu ra (mặc định `outputs/`)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    payload = build_report_payload(
        repo_url=repo_url,
        owner=owner,
        repo=repo,
        branch=branch,
        model_used=model_used,
        scoring_result=scoring_result,
        defense_question_sets=defense_question_sets,
        top_commits_by_author=top_commits_by_author,
        evaluation_criteria=evaluation_criteria,
        defense_criteria=defense_criteria,
    )

    json_path = out_path / "report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    md_path = out_path / "report.md"
    markdown_text = render_markdown_report(payload)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(markdown_text)

    return json_path, md_path
