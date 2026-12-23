"""Giao diện Demo Web bằng Streamlit cho hệ thống AI Agents phân tích commit và sinh câu hỏi phản biện."""

import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agents import CommitAnalyzerAgents, DEFAULT_MODEL, FALLBACK_MODELS
from src.extractor import fetch_commits, load_config, parse_github_url
from src.models import (
    ALL_COMMIT_CATEGORIES,
    ALL_QUESTION_LEVELS,
    DEFAULT_DEFENSE_CATEGORIES,
    DEFAULT_SCORE_WEIGHTS,
    CommitCategory,
    DefenseCriteria,
    DefenseQuestionSet,
    EvaluationCriteria,
    QuestionLevel,
)
from src.preprocessor import preprocess_commits
from src.report import (
    QUESTION_LEVEL_LABELS,
    build_report_payload,
    render_markdown_report,
)
from src.scorer import (
    DEFAULT_TOP_K_COMMITS,
    ScoringResult,
    normalize_score_weights,
    resolve_w_type,
    score_and_aggregate,
    select_top_commits_for_defense,
)

DEFAULT_REPO_URL = "https://github.com/Luclvan/onlinecourse"
CONFIG_PATH = "config.yaml"
CACHE_DIR = Path("outputs") / "cache"

CATEGORY_LABELS: dict[str, str] = {
    "feat": "feat — Tính năng mới",
    "fix": "fix — Sửa lỗi",
    "refactor": "refactor — Tái cấu trúc",
    "test": "test — Kiểm thử",
    "docs_chore": "docs_chore — Tài liệu / Cấu hình",
}

LEVEL_LABELS: dict[str, str] = {
    "Hieu_Logic": "Mức 1 — Hiểu logic (Hieu_Logic)",
    "Ly_Do_Thiet_Ke": "Mức 2 — Lý do thiết kế (Ly_Do_Thiet_Ke)",
    "Tinh_Huong_Loi": "Mức 3 — Tình huống lỗi (Tinh_Huong_Loi)",
}

EVAL_PRESETS: dict[str, list[CommitCategory]] = {
    "Mặc định (Đầy đủ 5 nhóm)": list(ALL_COMMIT_CATEGORIES),
    "Chỉ đánh giá tính năng mới (feat)": ["feat"],
    "Tập trung phát triển & sửa lỗi (feat + fix)": ["feat", "fix"],
    "Đánh giá chất lượng & kiểm thử (refactor + test)": ["refactor", "test"],
}

FOCUS_TOPIC_PRESETS: dict[str, str] = {
    "(Tự nhập tự do)": "",
    "Bảo mật, xác thực & phân quyền": "Tập trung hỏi về xử lý xác thực, phân quyền người dùng, kiểm tra dữ liệu đầu vào và lỗ hổng bảo mật.",
    "Xử lý ngoại lệ & dữ liệu biên": "Tập trung hỏi về các trường hợp biên, bắt ngoại lệ, xử lý lỗi bất thường và phục hồi trạng thái.",
    "Kiến trúc module & thiết kế API": "Tập trung hỏi về lý do phân tách module, thiết kế luồng dữ liệu, giao tiếp API và đánh đổi kiến trúc.",
    "Hiệu năng & xử lý dữ liệu": "Tập trung hỏi về độ phức tạp thuật toán, tối ưu truy vấn/vòng lặp và quản lý tài nguyên.",
}

MODEL_OPTIONS: list[str] = [
    DEFAULT_MODEL,
    *FALLBACK_MODELS,
    "gemini-2.5-pro",
]


def _init_session_state() -> None:
    """Khởi tạo các giá trị mặc định trong `st.session_state`."""
    defaults: dict[str, Any] = {
        "eval_allowed_categories": list(ALL_COMMIT_CATEGORIES),
        "def_focus_topic": "",
        "cleaned_commits": None,
        "evaluations": None,
        "scoring_result": None,
        "defense_sets": None,
        "report_payload": None,
        "report_md": None,
        "run_meta": None,
        "active_eval_criteria": None,
        "active_def_criteria": None,
        "last_custom_rubric": "",
        "action_feedback": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _on_eval_preset_change() -> None:
    """Đồng bộ danh sách category được chọn khi giảng viên đổi Preset đánh giá."""
    preset = st.session_state.get("eval_preset")
    if preset in EVAL_PRESETS:
        st.session_state["eval_allowed_categories"] = list(EVAL_PRESETS[preset])


def _on_focus_topic_preset_change() -> None:
    """Điền nhanh nội dung trọng tâm câu hỏi khi chọn từ danh sách gợi ý."""
    preset = st.session_state.get("def_topic_preset")
    if preset in FOCUS_TOPIC_PRESETS and FOCUS_TOPIC_PRESETS[preset]:
        st.session_state["def_focus_topic"] = FOCUS_TOPIC_PRESETS[preset]


def _parse_focus_paths(raw_paths: str) -> list[str]:
    """Tách chuỗi đường dẫn phân cách bằng dấu phẩy thành danh sách sạch."""
    return [part.strip() for part in (raw_paths or "").split(",") if part.strip()]


def _has_analysis_results() -> bool:
    """Kiểm tra đã có dữ liệu phân tích lưu trong `st.session_state` hay chưa."""
    return (
        st.session_state.get("cleaned_commits") is not None
        and st.session_state.get("evaluations") is not None
        and st.session_state.get("scoring_result") is not None
        and st.session_state.get("report_payload") is not None
    )


def _rebuild_reports_in_state() -> None:
    """Biên dịch lại `report_payload` và `report_md` từ dữ liệu hiện có trong `st.session_state`."""
    meta = st.session_state["run_meta"]
    scoring_result: ScoringResult = st.session_state["scoring_result"]
    defense_sets: list[DefenseQuestionSet] = st.session_state["defense_sets"] or []
    eval_criteria: Optional[EvaluationCriteria] = st.session_state["active_eval_criteria"]
    def_criteria: Optional[DefenseCriteria] = st.session_state["active_def_criteria"]

    payload = build_report_payload(
        repo_url=meta["repo_url"],
        owner=meta["owner"],
        repo=meta["repo"],
        branch=meta["branch"],
        model_used=meta["model_used"],
        scoring_result=scoring_result,
        defense_question_sets=defense_sets,
        top_commits_by_author=meta.get("top_commits_by_author") or {},
        evaluation_criteria=eval_criteria,
        defense_criteria=def_criteria,
    )
    st.session_state["report_payload"] = payload
    st.session_state["report_md"] = render_markdown_report(payload)


def _render_sidebar() -> tuple[dict[str, Any], EvaluationCriteria, DefenseCriteria, bool]:
    """Hiển thị toàn bộ Sidebar cấu hình và trả về thông số đã chọn."""
    default_w_type = resolve_w_type(CONFIG_PATH)

    with st.sidebar:
        st.title("Cấu hình phân tích")

        # --- Phần 1: Kho lưu trữ ---
        st.subheader("1. Kho lưu trữ GitHub")
        repo_url = st.text_input(
            "GitHub Repo URL",
            value=DEFAULT_REPO_URL,
            placeholder="https://github.com/owner/repo",
        )
        branch_input = st.text_input(
            "Nhánh (branch, tùy chọn)",
            value="",
            placeholder="Để trống = nhánh mặc định",
        )
        max_commits = st.slider(
            "Số commit tối đa",
            min_value=5,
            max_value=50,
            value=35,
            step=1,
        )
        model = st.selectbox(
            "Model Gemini",
            options=MODEL_OPTIONS,
            index=0,
        )
        use_cache = st.checkbox(
            "Dùng cache",
            value=True,
            help="Tận dụng kết quả chấm điểm Agent 1 đã lưu theo SHA (tách cache riêng khi có tiêu chí bổ sung).",
        )

        st.divider()

        # --- Phần 2: Tiêu chí đánh giá đóng góp ---
        st.subheader("2. Tiêu chí đánh giá đóng góp")
        st.selectbox(
            "Chọn nhanh Preset",
            options=list(EVAL_PRESETS.keys()),
            index=0,
            key="eval_preset",
            on_change=_on_eval_preset_change,
        )
        allowed_categories: list[CommitCategory] = st.multiselect(
            "Nhóm commit được tính điểm",
            options=list(ALL_COMMIT_CATEGORIES),
            key="eval_allowed_categories",
            format_func=lambda c: CATEGORY_LABELS.get(c, c),
        )

        with st.expander("Tùy chỉnh trọng số chi tiết", expanded=False):
            st.caption("Trọng số theo loại commit (`W_type`)")
            w_type_custom: dict[str, float] = {}
            for cat in ALL_COMMIT_CATEGORIES:
                w_type_custom[cat] = st.slider(
                    f"W_type: `{cat}`",
                    min_value=0.0,
                    max_value=2.0,
                    value=float(default_w_type.get(cat, 1.0)),
                    step=0.1,
                    key=f"w_type_{cat}",
                )

            st.caption("Trọng số 3 tiêu chí kỹ thuật (tự chuẩn hóa về tổng 100%)")
            w_tech = st.slider(
                "Độ phức tạp kỹ thuật (C_tech)",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_SCORE_WEIGHTS["technical_complexity"]),
                step=0.05,
            )
            w_arch = st.slider(
                "Tầm ảnh hưởng hệ thống (I_arch)",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_SCORE_WEIGHTS["architectural_impact"]),
                step=0.05,
            )
            w_qual = st.slider(
                "Chất lượng mã nguồn (Q_code)",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_SCORE_WEIGHTS["code_quality"]),
                step=0.05,
            )
            raw_score_weights = {
                "technical_complexity": w_tech,
                "architectural_impact": w_arch,
                "code_quality": w_qual,
            }
            norm_w = normalize_score_weights(raw_score_weights)
            st.info(
                f"Tỷ trọng sau chuẩn hóa: "
                f"Tech **{norm_w['technical_complexity'] * 100:.0f}%** · "
                f"Arch **{norm_w['architectural_impact'] * 100:.0f}%** · "
                f"Qual **{norm_w['code_quality'] * 100:.0f}%**"
            )

        custom_rubric = st.text_area(
            "Tiêu chí chấm bổ sung cho AI (tùy chọn)",
            value="",
            height=90,
            placeholder=(
                "Ví dụ: Ưu tiên chấm cao xử lý nghiệp vụ lõi, bảo mật, phân quyền; "
                "đánh giá thấp các sửa đổi giao diện đơn giản"
            ),
        )

        st.divider()

        # --- Phần 3: Tiêu chí đặt câu hỏi phản biện ---
        st.subheader("3. Tiêu chí đặt câu hỏi phản biện")
        selected_levels: list[QuestionLevel] = st.multiselect(
            "Cấp độ câu hỏi",
            options=list(ALL_QUESTION_LEVELS),
            default=list(ALL_QUESTION_LEVELS),
            format_func=lambda lvl: LEVEL_LABELS.get(lvl, lvl),
        )
        if not selected_levels:
            st.warning("Chưa chọn cấp độ câu hỏi; hệ thống sẽ tạm dùng đủ 3 cấp độ mặc định.")

        questions_per_author = st.slider(
            "Số câu hỏi mỗi thành viên",
            min_value=1,
            max_value=5,
            value=3,
            step=1,
        )
        target_categories: list[CommitCategory] = st.multiselect(
            "Nhóm commit ưu tiên hỏi",
            options=list(ALL_COMMIT_CATEGORIES),
            default=list(DEFAULT_DEFENSE_CATEGORIES),
            format_func=lambda c: CATEGORY_LABELS.get(c, c),
        )
        focus_paths_raw = st.text_input(
            "Phạm vi file / thư mục muốn tập trung (cách nhau bằng dấu phẩy)",
            value="",
            placeholder="controllers/, AuthController.php",
        )
        st.selectbox(
            "Gợi ý trọng tâm nhanh",
            options=list(FOCUS_TOPIC_PRESETS.keys()),
            index=0,
            key="def_topic_preset",
            on_change=_on_focus_topic_preset_change,
        )
        focus_topic = st.text_area(
            "Trọng tâm đặt câu hỏi phản biện",
            height=85,
            key="def_focus_topic",
            placeholder="Ví dụ: Tập trung hỏi về xử lý ngoại lệ, bảo mật và phân quyền",
        )

        st.divider()

        run_full_clicked = st.button(
            "Chạy phân tích toàn bộ",
            type="primary",
            use_container_width=True,
        )

        # Kiểm tra nhanh biến môi trường
        if not os.getenv("GEMINI_API_KEY", "").strip():
            st.error("Thiếu `GEMINI_API_KEY` trong môi trường hoặc tệp `.env`.")
        if not os.getenv("GITHUB_TOKEN", "").strip():
            st.caption("Chưa có `GITHUB_TOKEN`: GitHub API giới hạn 60 request/giờ.")

    repo_params = {
        "repo_url": repo_url.strip(),
        "branch": branch_input.strip() or None,
        "max_commits": int(max_commits),
        "model": model,
        "use_cache": bool(use_cache),
    }
    eval_criteria = EvaluationCriteria(
        allowed_categories=allowed_categories,
        w_type=w_type_custom,
        score_weights=raw_score_weights,
        custom_rubric=custom_rubric.strip(),
    )
    def_criteria = DefenseCriteria(
        question_levels=selected_levels or list(ALL_QUESTION_LEVELS),
        questions_per_author=int(questions_per_author),
        target_categories=target_categories,
        focus_paths=_parse_focus_paths(focus_paths_raw),
        focus_topic=focus_topic.strip(),
    )
    return repo_params, eval_criteria, def_criteria, run_full_clicked


def _run_full_pipeline(
    repo_params: dict[str, Any],
    eval_criteria: EvaluationCriteria,
    def_criteria: DefenseCriteria,
) -> None:
    """Chạy toàn bộ pipeline 5 tầng và lưu kết quả vào `st.session_state`."""
    repo_url = repo_params["repo_url"]
    branch = repo_params["branch"]
    max_commits = repo_params["max_commits"]
    model = repo_params["model"]
    use_cache = repo_params["use_cache"]

    if not os.getenv("GEMINI_API_KEY", "").strip():
        st.error("Không thể chạy AI Agent vì thiếu `GEMINI_API_KEY` trong `.env` hoặc biến môi trường.")
        return

    try:
        owner, repo = parse_github_url(repo_url)
    except ValueError as exc:
        st.error(f"URL GitHub không hợp lệ: {exc}")
        return

    config = load_config(CONFIG_PATH)
    top_k = int(config.get("top_k_commits", DEFAULT_TOP_K_COMMITS))

    with st.status(
        f"Đang chạy phân tích repository `{owner}/{repo}`...",
        expanded=True,
    ) as status:
        try:
            # Tầng 1: Thu thập GitHub
            st.write("**1. Thu thập GitHub:** Đang tải danh sách và chi tiết commit từ GitHub REST API...")
            raw_commits = fetch_commits(
                url=repo_url,
                branch=branch,
                max_commits=max_commits,
                config_path=CONFIG_PATH,
            )
            if not raw_commits:
                status.update(label="Không tìm thấy commit hợp lệ nào.", state="error", expanded=True)
                st.warning("Repository không có commit hợp lệ hoặc không thể truy cập nhánh đã chọn.")
                return
            st.write(f"→ Đã thu thập **{len(raw_commits)}** commit hợp lệ (đã bỏ qua merge commit).")

            # Tầng 2: Lọc nhiễu
            st.write("**2. Lọc nhiễu:** Đang áp dụng bộ lọc 3 lớp và phân luồng xử lý...")
            cleaned_commits = preprocess_commits(raw_commits, config_path=CONFIG_PATH)
            empty_cnt = sum(1 for c in cleaned_commits if c.is_empty_after_filter)
            mr_cnt = sum(1 for c in cleaned_commits if c.needs_map_reduce)
            direct_cnt = len(cleaned_commits) - empty_cnt - mr_cnt
            st.write(
                f"→ Hoàn tất lọc nhiễu: Rỗng 0-token **{empty_cnt}** | Trực tiếp **{direct_cnt}** | Map-Reduce **{mr_cnt}**."
            )

            # Tầng 3: Agent 1 chấm điểm
            st.write(f"**3. Agent 1 chấm điểm:** Đang phân tích kỹ thuật với `{model}`...")
            agents = CommitAnalyzerAgents(model=model, cache_dir=CACHE_DIR)
            evaluations = agents.evaluate_commits(
                cleaned_commits=cleaned_commits,
                owner=owner,
                repo=repo,
                use_cache=use_cache,
                evaluation_criteria=eval_criteria,
            )
            st.write(
                f"→ Agent 1 (`{agents.active_model}`) đã chấm xong **{len(evaluations)}** commit "
                f"(lượt gọi Tool: **{sum(e.tool_calls_used for e in evaluations)}**)."
            )

            # Tầng 4a: Tổng hợp điểm
            st.write("**4a. Tổng hợp điểm:** Đang tính CommitScore, tỷ lệ đóng góp & phát hiện ngoại lai...")
            scoring_result = score_and_aggregate(
                cleaned_commits=cleaned_commits,
                evaluations=evaluations,
                config_path=CONFIG_PATH,
                evaluation_criteria=eval_criteria,
            )

            # Tầng 4b: Agent 2 sinh câu hỏi
            st.write("**4b. Agent 2 sinh câu hỏi:** Đang chọn Top commit và tự kiểm chứng câu hỏi phản biện...")
            defense_sets: list[DefenseQuestionSet] = []
            top_commits_by_author: dict[str, list[str]] = {}
            for contrib in scoring_result.author_contributions:
                top_commits = select_top_commits_for_defense(
                    scoring_result.scored_commits,
                    author=contrib.author,
                    top_k=top_k,
                    defense_criteria=def_criteria,
                )
                top_commits_by_author[contrib.author] = [sc.commit.sha for sc in top_commits]
                qset = agents.generate_defense_questions(
                    author=contrib.author,
                    top_commits=top_commits,
                    defense_criteria=def_criteria,
                )
                defense_sets.append(qset)
            st.write(
                f"→ Đã sinh câu hỏi phản biện cho **{len(defense_sets)}** thành viên "
                f"(tổng vòng tự sửa lỗi: **{sum(q.verification_retries for q in defense_sets)}**)."
            )

            # Tầng 5: Tạo báo cáo
            st.write("**5. Tạo báo cáo:** Đang kết xuất dữ liệu JSON và Markdown...")
            st.session_state["cleaned_commits"] = cleaned_commits
            st.session_state["evaluations"] = evaluations
            st.session_state["scoring_result"] = scoring_result
            st.session_state["defense_sets"] = defense_sets
            st.session_state["active_eval_criteria"] = eval_criteria
            st.session_state["active_def_criteria"] = def_criteria
            st.session_state["last_custom_rubric"] = eval_criteria.custom_rubric
            st.session_state["run_meta"] = {
                "repo_url": repo_url,
                "owner": owner,
                "repo": repo,
                "branch": branch,
                "model_used": agents.active_model,
                "top_k": top_k,
                "top_commits_by_author": top_commits_by_author,
            }
            _rebuild_reports_in_state()
            st.session_state["action_feedback"] = (
                "success",
                f"Đã hoàn tất phân tích `{owner}/{repo}` ({len(cleaned_commits)} commit).",
            )
            status.update(label="Phân tích hoàn tất!", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Phân tích thất bại", state="error", expanded=True)
            st.error(f"Đã xảy ra lỗi trong quá trình chạy pipeline: {exc}")


def _recalculate_scores_instant(eval_criteria: EvaluationCriteria) -> None:
    """Chạy lại `score_and_aggregate` tức thì mà không gọi lại Gemini API."""
    cleaned_commits = st.session_state["cleaned_commits"]
    evaluations = st.session_state["evaluations"]

    scoring_result = score_and_aggregate(
        cleaned_commits=cleaned_commits,
        evaluations=evaluations,
        config_path=CONFIG_PATH,
        evaluation_criteria=eval_criteria,
    )
    st.session_state["scoring_result"] = scoring_result
    st.session_state["active_eval_criteria"] = eval_criteria
    _rebuild_reports_in_state()

    prev_rubric = (st.session_state.get("last_custom_rubric") or "").strip()
    curr_rubric = eval_criteria.custom_rubric.strip()
    if curr_rubric != prev_rubric:
        st.session_state["action_feedback"] = (
            "warning",
            "Đã cập nhật điểm số tức thì theo bộ lọc/trọng số mới. "
            "Lưu ý: Bạn vừa thay đổi 'Tiêu chí chấm bổ sung cho AI (custom_rubric)' — "
            "vui lòng bấm 'Chạy phân tích toàn bộ' để Agent 1 chấm lại nội dung diff theo rubric mới.",
        )
    else:
        st.session_state["action_feedback"] = (
            "success",
            "Đã cập nhật điểm tổng hợp và báo cáo tức thì (không gọi Gemini API).",
        )


def _regenerate_defense_questions(
    model: str,
    def_criteria: DefenseCriteria,
) -> None:
    """Chỉ chạy lại `select_top_commits_for_defense` + Agent 2 theo `DefenseCriteria` mới."""
    if not os.getenv("GEMINI_API_KEY", "").strip():
        st.session_state["action_feedback"] = (
            "error",
            "Không thể sinh lại câu hỏi vì thiếu `GEMINI_API_KEY` trong `.env` hoặc biến môi trường.",
        )
        return

    scoring_result: ScoringResult = st.session_state["scoring_result"]
    meta = st.session_state["run_meta"]
    top_k = int(meta.get("top_k", DEFAULT_TOP_K_COMMITS))

    try:
        with st.spinner("Agent 2 đang sinh lại và kiểm chứng câu hỏi theo tiêu chí mới..."):
            agents = CommitAnalyzerAgents(model=model, cache_dir=CACHE_DIR)
            defense_sets: list[DefenseQuestionSet] = []
            top_commits_by_author: dict[str, list[str]] = {}
            for contrib in scoring_result.author_contributions:
                top_commits = select_top_commits_for_defense(
                    scoring_result.scored_commits,
                    author=contrib.author,
                    top_k=top_k,
                    defense_criteria=def_criteria,
                )
                top_commits_by_author[contrib.author] = [sc.commit.sha for sc in top_commits]
                qset = agents.generate_defense_questions(
                    author=contrib.author,
                    top_commits=top_commits,
                    defense_criteria=def_criteria,
                )
                defense_sets.append(qset)

            st.session_state["defense_sets"] = defense_sets
            st.session_state["active_def_criteria"] = def_criteria
            meta["top_commits_by_author"] = top_commits_by_author
            meta["model_used"] = agents.active_model
            _rebuild_reports_in_state()

        st.session_state["action_feedback"] = (
            "success",
            f"Đã sinh lại bộ câu hỏi phản biện cho {len(defense_sets)} thành viên theo tiêu chí mới.",
        )
    except Exception as exc:
        st.session_state["action_feedback"] = (
            "error",
            f"Lỗi khi sinh lại câu hỏi phản biện: {exc}",
        )


def _render_tab_overview(
    scoring_result: ScoringResult,
    report_payload: dict[str, Any],
) -> None:
    """Tab 1 — Tổng quan KPI, biểu đồ Plotly, bảng đóng góp và 2 commit ngoại lai."""
    summary = report_payload["summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Tổng commit",
        f"{summary['total_commits']}",
        help=f"Rỗng 0-token: {summary['empty_after_filter_commits']} | Map-Reduce: {summary['map_reduce_commits']}",
    )
    k2.metric("Tổng LOC (+/-)", f"{summary['total_loc']:,}")
    k3.metric(
        "Tỷ lệ lọc nhiễu",
        f"{summary['noise_reduction_pct']:.2f}%",
        help=f"{summary['raw_diff_chars']:,} → {summary['cleaned_diff_chars']:,} ký tự",
    )
    k4.metric(
        "Số lượt Tool Calling",
        f"{summary['total_tool_calls']}",
        help=f"Vòng tự sửa Agent 2: {summary['total_verification_retries']}",
    )

    st.subheader("So sánh tỷ lệ đóng góp giữa các thành viên")
    contributions = scoring_result.author_contributions
    if not contributions:
        st.info("Chưa có dữ liệu đóng góp thành viên.")
    else:
        authors = [c.author for c in contributions]
        fig = go.Figure(
            data=[
                go.Bar(
                    name="% Số Commit",
                    x=authors,
                    y=[c.commit_pct for c in contributions],
                    text=[f"{c.commit_pct:.1f}%" for c in contributions],
                    textposition="outside",
                    marker_color="#64748B",
                ),
                go.Bar(
                    name="% LOC (+/-)",
                    x=authors,
                    y=[c.loc_pct for c in contributions],
                    text=[f"{c.loc_pct:.1f}%" for c in contributions],
                    textposition="outside",
                    marker_color="#F59E0B",
                ),
                go.Bar(
                    name="% Điểm AI",
                    x=authors,
                    y=[c.ai_score_pct for c in contributions],
                    text=[f"{c.ai_score_pct:.1f}%" for c in contributions],
                    textposition="outside",
                    marker_color="#2563EB",
                ),
            ]
        )
        fig.update_layout(
            barmode="group",
            xaxis_title="Thành viên",
            yaxis_title="Tỷ lệ đóng góp (%)",
            yaxis=dict(range=[0, 115]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=40, b=20, l=20, r=20),
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Bảng tổng hợp đóng góp & phân bố loại commit")
        rows = []
        for c in contributions:
            cats = c.category_counts or {}
            diff_sign = "+" if c.ai_vs_loc_diff_pct > 0 else ""
            rows.append(
                {
                    "Thành viên": c.author,
                    "Số Commit": c.commit_count,
                    "% Commit": round(c.commit_pct, 2),
                    "Tổng LOC": c.total_loc,
                    "Thêm / Xóa": f"+{c.total_additions} / -{c.total_deletions}",
                    "% LOC": round(c.loc_pct, 2),
                    "Điểm AI": round(c.total_score, 2),
                    "% Điểm AI": round(c.ai_score_pct, 2),
                    "Chênh lệch (%AI - %LOC)": f"{diff_sign}{c.ai_vs_loc_diff_pct:.2f}%",
                    "Lượt Tool": c.tool_calls_used,
                    "feat": cats.get("feat", 0),
                    "fix": cats.get("fix", 0),
                    "refactor": cats.get("refactor", 0),
                    "test": cats.get("test", 0),
                    "docs_chore": cats.get("docs_chore", 0),
                }
            )
        df_contrib = pd.DataFrame(rows)
        st.dataframe(df_contrib, use_container_width=True, hide_index=True)

    st.subheader("Phát hiện 2 dạng commit ngoại lai (Outliers)")
    outliers = scoring_result.outliers
    st.caption(
        f"Trung vị toàn repo: LOC = `{outliers.median_loc}` | CommitScore = `{outliers.median_commit_score:.2f}`"
    )
    col_hl, col_lh = st.columns(2)

    with col_hl:
        with st.container(border=True):
            st.markdown("#### Dạng 1: LOC rất lớn nhưng điểm AI thấp")
            o1 = outliers.high_loc_low_score
            if o1 is None:
                st.info("Không phát hiện commit ngoại lai rõ rệt ở nhóm này.")
            else:
                st.warning(
                    f"**`{o1.sha[:7]}`** · Tác giả: `{o1.author}` · Nhóm: `{o1.category}`\n\n"
                    f"LOC = **{o1.loc:,}** | CommitScore = **{o1.commit_score:.2f}**"
                )
                st.markdown(f"**Thông điệp:** {o1.message or '(trống)'}")
                st.markdown(f"**Nhận định thống kê:** {o1.explanation}")
                st.markdown(f"**Lập luận AI:** {o1.reasoning}")
                if o1.valid_files:
                    st.markdown(
                        "**Tệp liên quan:** " + ", ".join(f"`{f}`" for f in o1.valid_files)
                    )

    with col_lh:
        with st.container(border=True):
            st.markdown("#### Dạng 2: LOC nhỏ nhưng điểm AI cao")
            o2 = outliers.low_loc_high_score
            if o2 is None:
                st.info("Không phát hiện commit ngoại lai rõ rệt ở nhóm này.")
            else:
                st.success(
                    f"**`{o2.sha[:7]}`** · Tác giả: `{o2.author}` · Nhóm: `{o2.category}`\n\n"
                    f"LOC = **{o2.loc:,}** | CommitScore = **{o2.commit_score:.2f}**"
                )
                st.markdown(f"**Thông điệp:** {o2.message or '(trống)'}")
                st.markdown(f"**Nhận định thống kê:** {o2.explanation}")
                st.markdown(f"**Lập luận AI:** {o2.reasoning}")
                if o2.valid_files:
                    st.markdown(
                        "**Tệp liên quan:** " + ", ".join(f"`{f}`" for f in o2.valid_files)
                    )


def _render_tab_commits(scoring_result: ScoringResult) -> None:
    """Tab 2 — Bộ lọc, bảng tóm tắt và chi tiết từng commit."""
    scored_commits = scoring_result.scored_commits
    if not scored_commits:
        st.info("Chưa có dữ liệu commit.")
        return

    authors = sorted({sc.commit.author_normalized for sc in scored_commits})
    f1, f2, f3 = st.columns(3)
    selected_author = f1.selectbox("Lọc theo thành viên", options=["Tất cả", *authors])
    selected_category = f2.selectbox(
        "Lọc theo loại commit",
        options=["Tất cả", *ALL_COMMIT_CATEGORIES],
    )
    selected_status = f3.selectbox(
        "Lọc theo trạng thái tính điểm",
        options=["Tất cả", "Được tính điểm", "Ngoài tiêu chí"],
    )

    filtered = []
    for sc in scored_commits:
        if selected_author != "Tất cả" and sc.commit.author_normalized != selected_author:
            continue
        if selected_category != "Tất cả" and sc.evaluation.category != selected_category:
            continue
        if selected_status == "Được tính điểm" and not sc.included_in_scoring:
            continue
        if selected_status == "Ngoài tiêu chí" and sc.included_in_scoring:
            continue
        filtered.append(sc)

    st.caption(f"Đang hiển thị **{len(filtered)} / {len(scored_commits)}** commit.")
    if not filtered:
        st.info("Không có commit nào khớp bộ lọc hiện tại.")
        return

    table_rows = []
    for sc in filtered:
        msg_first = sc.commit.message.splitlines()[0] if sc.commit.message else ""
        if sc.commit.is_empty_after_filter:
            route_label = "Rỗng (0-token)"
        elif sc.commit.needs_map_reduce:
            route_label = "Map-Reduce"
        else:
            route_label = "Trực tiếp"

        ev = sc.evaluation
        scores = ev.scores
        table_rows.append(
            {
                "SHA": sc.commit.sha[:7],
                "Tác giả": sc.commit.author_normalized,
                "Loại": ev.category,
                "Tech / Arch / Qual": f"{scores.technical_complexity}/{scores.architectural_impact}/{scores.code_quality}",
                "W_type": sc.weight,
                "CommitScore": round(sc.commit_score, 2),
                "Trạng thái": "Được tính điểm" if sc.included_in_scoring else "Ngoài tiêu chí",
                "LOC": sc.loc,
                "Tool": ev.tool_calls_used,
                "Luồng": route_label,
                "Thông điệp": msg_first[:80],
            }
        )

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.subheader("Chi tiết đánh giá từng commit")
    for sc in filtered:
        ev = sc.evaluation
        scores = ev.scores
        msg_first = sc.commit.message.splitlines()[0] if sc.commit.message else "(không có thông điệp)"
        status_label = "Được tính điểm" if sc.included_in_scoring else "Ngoài tiêu chí"
        header = (
            f"[{sc.commit.sha[:7]}] {sc.commit.author_normalized} · {ev.category} · "
            f"CommitScore: {sc.commit_score:.2f} ({status_label}) — {msg_first[:70]}"
        )
        with st.expander(header, expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "C_tech / I_arch / Q_code",
                f"{scores.technical_complexity} / {scores.architectural_impact} / {scores.code_quality}",
            )
            m2.metric("Trọng số W_type", f"{sc.weight:.2f}")
            m3.metric("CommitScore", f"{sc.commit_score:.2f}")
            m4.metric("LOC (+ / -)", f"{sc.loc} (+{sc.commit.total_additions}/-{sc.commit.total_deletions})")

            st.markdown(f"**SHA đầy đủ:** `{sc.commit.sha}` | **Ngày:** `{sc.commit.date}` | **Trạng thái:** `{status_label}`")
            st.markdown(f"**Lập luận (`reasoning`):** {ev.reasoning}")
            symbols_str = ", ".join(f"`{sym}`" for sym in ev.key_symbols) if ev.key_symbols else "(không có)"
            st.markdown(f"**Ký hiệu trọng tâm (`key_symbols`):** {symbols_str}")
            files_str = ", ".join(f"`{f}`" for f in sc.commit.valid_files) if sc.commit.valid_files else "(đã lọc hết)"
            st.markdown(f"**Tệp hợp lệ (`valid_files`):** {files_str}")


def _render_tab_defense(
    defense_sets: list[DefenseQuestionSet],
    scoring_result: ScoringResult,
    report_payload: dict[str, Any],
    def_criteria: Optional[DefenseCriteria],
) -> None:
    """Tab 3 — Hiển thị tiêu chí áp dụng và bộ câu hỏi phản biện theo từng thành viên."""
    if def_criteria is not None:
        levels_str = ", ".join(f"`{lvl}`" for lvl in def_criteria.question_levels)
        cats_str = ", ".join(f"`{cat}`" for cat in def_criteria.target_categories) or "(không có)"
        info_lines = [
            f"**Tiêu chí đặt câu hỏi đang áp dụng:** `{def_criteria.questions_per_author}` câu/thành viên · "
            f"Cấp độ: {levels_str} · Nhóm commit mục tiêu: {cats_str}"
        ]
        if def_criteria.focus_paths:
            paths_str = ", ".join(f"`{p}`" for p in def_criteria.focus_paths)
            info_lines.append(f"**Phạm vi file/thư mục ưu tiên (`focus_paths`):** {paths_str}")
        if def_criteria.focus_topic:
            info_lines.append(f"**Trọng tâm câu hỏi (`focus_topic`):** {def_criteria.focus_topic}")
        st.info("\n\n".join(info_lines))

    if not defense_sets:
        st.info("Chưa có bộ câu hỏi phản biện nào được tạo.")
        return

    contrib_map = {c.author: c for c in scoring_result.author_contributions}
    top_map = report_payload.get("top_commits_for_defense") or {}

    member_tabs = st.tabs(
        [f"{qset.author} ({len(qset.defense_questions)} câu)" for qset in defense_sets]
    )
    for tab, qset in zip(member_tabs, defense_sets):
        with tab:
            contrib = contrib_map.get(qset.author)
            top_shas = top_map.get(qset.author, [])
            meta_parts = []
            if contrib is not None:
                meta_parts.append(
                    f"**Tổng điểm AI:** `{contrib.total_score:.2f}` (`{contrib.ai_score_pct:.2f}%`)"
                )
            meta_parts.append(f"**Vòng tự kiểm tra sửa lỗi:** `{qset.verification_retries}`")
            if top_shas:
                meta_parts.append(
                    "**Top commit căn cứ:** " + ", ".join(f"`{s[:7]}`" for s in top_shas)
                )
            st.markdown(" · ".join(meta_parts))

            if not qset.defense_questions:
                st.warning(
                    "Không có commit hợp lệ phù hợp với tiêu chí hiện tại để sinh câu hỏi phản biện cho thành viên này."
                )
                continue

            for idx, q in enumerate(qset.defense_questions, start=1):
                level_label = QUESTION_LEVEL_LABELS.get(q.question_level, q.question_level)
                with st.container(border=True):
                    st.markdown(f"#### Câu {idx} · `{level_label}`")
                    st.markdown(
                        f"**Commit SHA:** `{q.commit_sha[:7]}` (`{q.commit_sha}`) · "
                        f"**Tệp (`file_reference`):** `{q.file_reference}` · "
                        f"**Ký hiệu (`symbol_reference`):** `{q.symbol_reference}`"
                    )
                    st.markdown(f"**Câu hỏi:** {q.question}")
                    with st.expander("Xem gợi ý đáp án", expanded=False):
                        if q.expected_answer_points:
                            for point in q.expected_answer_points:
                                st.markdown(f"- {point}")
                        else:
                            st.caption("Không có gợi ý đáp án.")


def _render_tab_report(report_payload: dict[str, Any], report_md: str) -> None:
    """Tab 4 — Tải báo cáo Markdown/JSON và xem trước báo cáo Markdown."""
    json_str = json.dumps(report_payload, ensure_ascii=False, indent=2)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Tải báo cáo Markdown (`report.md`)",
        data=report_md,
        file_name="report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    dl2.download_button(
        label="Tải dữ liệu JSON (`report.json`)",
        data=json_str,
        file_name="report.json",
        mime="application/json",
        use_container_width=True,
    )

    st.subheader("Xem trước báo cáo Markdown")
    with st.container(border=True):
        st.markdown(report_md)


def main() -> None:
    """Điểm khởi chạy giao diện Streamlit."""
    load_dotenv()
    st.set_page_config(
        page_title="Commit AI Agent — Đánh giá & Phản biện",
        page_icon="🔍",
        layout="wide",
    )
    _init_session_state()

    st.title("Hệ thống AI Agents Phân tích Commit & Sinh Câu hỏi Phản biện")
    st.caption(
        "Đánh giá đóng góp thực chất theo diff đã lọc nhiễu (tầng 1–4a) và sinh câu hỏi phản biện "
        "chống bịa đặt bám sát mã nguồn (tầng 4b–5)."
    )

    repo_params, eval_criteria, def_criteria, run_full_clicked = _render_sidebar()

    if run_full_clicked:
        _run_full_pipeline(repo_params, eval_criteria, def_criteria)

    if _has_analysis_results():
        # Thanh tác vụ nhanh
        bar_col1, bar_col2 = st.columns(2)
        with bar_col1:
            if st.button(
                "Cập nhật điểm theo bộ lọc/trọng số mới (Tức thì)",
                use_container_width=True,
            ):
                _recalculate_scores_instant(eval_criteria)
        with bar_col2:
            if st.button(
                "Sinh lại câu hỏi theo tiêu chí mới",
                use_container_width=True,
            ):
                _regenerate_defense_questions(repo_params["model"], def_criteria)

        feedback = st.session_state.pop("action_feedback", None)
        if feedback:
            level, msg = feedback
            if level == "success":
                st.success(msg)
            elif level == "warning":
                st.warning(msg)
            elif level == "error":
                st.error(msg)
            else:
                st.info(msg)

        scoring_result: ScoringResult = st.session_state["scoring_result"]
        defense_sets: list[DefenseQuestionSet] = st.session_state["defense_sets"] or []
        report_payload: dict[str, Any] = st.session_state["report_payload"]
        report_md: str = st.session_state["report_md"] or ""
        active_def_criteria: Optional[DefenseCriteria] = st.session_state.get("active_def_criteria")

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "Tổng quan & Đóng góp",
                "Chi tiết Commit",
                "Câu hỏi phản biện",
                "Xuất báo cáo",
            ]
        )
        with tab1:
            _render_tab_overview(scoring_result, report_payload)
        with tab2:
            _render_tab_commits(scoring_result)
        with tab3:
            _render_tab_defense(
                defense_sets,
                scoring_result,
                report_payload,
                active_def_criteria,
            )
        with tab4:
            _render_tab_report(report_payload, report_md)
    else:
        st.info(
            "Hãy cấu hình kho lưu trữ GitHub và các tiêu chí đánh giá/phản biện ở thanh bên trái, "
            "sau đó nhấn **Chạy phân tích toàn bộ** để bắt đầu."
        )


if __name__ == "__main__":
    main()
