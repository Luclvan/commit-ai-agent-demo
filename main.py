"""Điểm khởi chạy CLI cho hệ thống AI Agents phân tích lịch sử commit và sinh câu hỏi phản biện."""

import argparse
import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.agents import CommitAnalyzerAgents, DEFAULT_MODEL
from src.extractor import fetch_commits, load_config, parse_github_url
from src.models import DefenseQuestionSet
from src.preprocessor import preprocess_commits
from src.report import export_reports
from src.scorer import (
    DEFAULT_TOP_K_COMMITS,
    score_and_aggregate,
    select_top_commits_for_defense,
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="AI Agents phân tích lịch sử commit đánh giá đóng góp cá nhân và sinh câu hỏi phản biện."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="URL repository GitHub (ví dụ: https://github.com/owner/repo)",
    )
    parser.add_argument(
        "--branch",
        default=None,
        help="Tên nhánh cần phân tích (mặc định: nhánh chính của repository)",
    )
    parser.add_argument(
        "--max-commits",
        type=int,
        default=35,
        help="Số lượng commit tối đa cần phân tích sau khi bỏ qua Merge Commit (mặc định: 35)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Đường dẫn tới tệp cấu hình config.yaml (mặc định: config.yaml)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Tên model Gemini sử dụng (mặc định: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Tắt checkpoint cache khi chạy thử nghiệm độ ổn định",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Thư mục lưu báo cáo report.json và report.md (mặc định: outputs)",
    )
    return parser.parse_args(argv)


def run_pipeline(
    url: str,
    branch: Optional[str] = None,
    max_commits: int = 35,
    config_path: str = "config.yaml",
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
    output_dir: str = "outputs",
) -> tuple[Path, Path]:
    """Chạy toàn bộ pipeline 5 tầng từ trích xuất GitHub đến xuất báo cáo."""
    load_dotenv()
    owner, repo = parse_github_url(url)
    config = load_config(config_path)
    top_k = int(config.get("top_k_commits", DEFAULT_TOP_K_COMMITS))

    print(f"=== Bắt đầu phân tích repository: {owner}/{repo} ===")

    # Tầng 1: Trích xuất dữ liệu commit từ GitHub REST API v3
    raw_commits = fetch_commits(
        url=url,
        branch=branch,
        max_commits=max_commits,
        config_path=config_path,
    )
    print(f"[Tầng 1] Đã thu thập {len(raw_commits)} commit hợp lệ.")

    # Tầng 2: Bộ lọc nhiễu 3 lớp và phân luồng 3 nhánh
    cleaned_commits = preprocess_commits(raw_commits, config_path=config_path)
    empty_count = sum(1 for c in cleaned_commits if c.is_empty_after_filter)
    mr_count = sum(1 for c in cleaned_commits if c.needs_map_reduce)
    print(
        f"[Tầng 2] Tiền xử lý hoàn tất: {len(cleaned_commits)} commit "
        f"(Rỗng: {empty_count} | Trực tiếp: {len(cleaned_commits) - empty_count - mr_count} | Map-Reduce: {mr_count})."
    )

    # Tầng 3: Agent 1 chấm điểm commit (có Checkpoint Cache + Tool Calling + Map-Reduce)
    agents = CommitAnalyzerAgents(model=model, cache_dir=Path(output_dir) / "cache")
    evaluations = agents.evaluate_commits(
        cleaned_commits=cleaned_commits,
        owner=owner,
        repo=repo,
        use_cache=use_cache,
    )
    print(
        f"[Tầng 3] Agent 1 ({agents.active_model}) đã chấm xong {len(evaluations)} commit "
        f"(Tổng lượt gọi Tool: {sum(e.tool_calls_used for e in evaluations)})."
    )

    # Tầng 4a: Tính CommitScore, tổng hợp đóng góp thành viên & phát hiện Outliers
    scoring_result = score_and_aggregate(
        cleaned_commits=cleaned_commits,
        evaluations=evaluations,
        config_path=config_path,
    )

    # Tầng 4b: Agent 2 sinh câu hỏi phản biện + vòng tự kiểm tra chống bịa đặt cho từng thành viên
    defense_sets: list[DefenseQuestionSet] = []
    top_commits_by_author: dict[str, list[str]] = {}
    for contrib in scoring_result.author_contributions:
        top_commits = select_top_commits_for_defense(
            scoring_result.scored_commits,
            author=contrib.author,
            top_k=top_k,
        )
        top_commits_by_author[contrib.author] = [sc.commit.sha for sc in top_commits]
        qset = agents.generate_defense_questions(
            author=contrib.author,
            top_commits=top_commits,
        )
        defense_sets.append(qset)

    total_retries = sum(q.verification_retries for q in defense_sets)
    print(
        f"[Tầng 4] Agent 2 đã sinh câu hỏi phản biện cho {len(defense_sets)} thành viên "
        f"(Tổng vòng tự sửa lỗi: {total_retries})."
    )

    # Tầng 5: Xuất báo cáo report.json & report.md
    json_path, md_path = export_reports(
        repo_url=url,
        owner=owner,
        repo=repo,
        branch=branch,
        model_used=agents.active_model,
        scoring_result=scoring_result,
        defense_question_sets=defense_sets,
        top_commits_by_author=top_commits_by_author,
        output_dir=output_dir,
    )
    print(f"[Tầng 5] Đã xuất báo cáo thành công:\n  - JSON: {json_path}\n  - Markdown: {md_path}")
    return json_path, md_path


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
    run_pipeline(
        url=args.url,
        branch=args.branch,
        max_commits=args.max_commits,
        config_path=args.config,
        model=args.model,
        use_cache=not args.no_cache,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
