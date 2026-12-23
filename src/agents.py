"""Tầng 3 & Tầng 4b (AI Agents): Chấm điểm commit (Tool Calling + Map-Reduce) và sinh câu hỏi phản biện có vòng tự kiểm tra."""

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional, Sequence, Type, TypeVar, Union

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from src.extractor import get_file_content, parse_github_url
from src.models import (
    ALL_QUESTION_LEVELS,
    CleanedCommit,
    CommitEvaluation,
    CommitScores,
    DefenseCriteria,
    DefenseQuestionSet,
    EvaluationCriteria,
)
from src.preprocessor import parse_filtered_diff_files, split_diff_into_chunks

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash")

DEFAULT_CACHE_DIR = Path("outputs/cache")
GEMINI_RATE_LIMIT_BACKOFF_SECONDS = (2, 4, 8, 16)
MAX_TOOL_CALLS_PER_COMMIT = 2
MAX_PYDANTIC_RETRIES = 2
MAX_VERIFICATION_RETRIES = 2
MAP_CHUNK_MAX_CHARS = 8000

TModel = TypeVar("TModel", bound=BaseModel)

SCORER_SYSTEM_INSTRUCTION = """Bạn là Chuyên gia Kiến trúc Phần mềm và Kiểm toán Mã nguồn (Senior Code Reviewer).
Nhiệm vụ của bạn là phân tích diff thực tế của một commit Git, phân loại đúng bản chất thay đổi và chấm điểm khách quan.

BẢNG TIÊU CHÍ CHẤM ĐIỂM (Thang 1 đến 5):
1. technical_complexity (Độ phức tạp kỹ thuật):
   - 1: Rất đơn giản (sửa text/hằng số, log, cấu hình nhỏ, CRUD cơ bản không có logic rẽ nhánh).
   - 2: Đơn giản (thêm điều kiện kiểm tra/validation, ánh xạ dữ liệu hoặc hàm tiện ích ngắn).
   - 3: Trung bình (luồng nghiệp vụ nhiều bước, tích hợp API/DB, xử lý bất đồng bộ hoặc nhiều trường hợp biên).
   - 4: Cao (thuật toán phức tạp, tối ưu hiệu năng, concurrency/retry/error-recovery, bảo mật hoặc trừu tượng hóa phức tạp).
   - 5: Rất cao (thiết kế lõi thuật toán chuyên sâu, xử lý đồng thời/phân tán/engine cực kỳ phức tạp).

2. architectural_impact (Tầm ảnh hưởng hệ thống):
   - 1: Cục bộ trong một hàm nhỏ hoặc tệp không trọng yếu.
   - 2: Ảnh hưởng nội bộ một module/component đơn lẻ.
   - 3: Ảnh hưởng một tính năng hoàn chỉnh hoặc thay đổi giao tiếp giữa vài module.
   - 4: Tác động đa module, thay đổi schema, core pipeline hoặc luồng dữ liệu chính.
   - 5: Tái cấu trúc nền tảng cốt lõi ảnh hưởng toàn bộ kiến trúc hệ thống.

3. code_quality (Chất lượng mã nguồn):
   - 1: Rối rắm, trùng lặp, đặt tên khó hiểu, thiếu xử lý lỗi hiển nhiên.
   - 2: Hoạt động được nhưng hàm dài, lồng sâu hoặc khó bảo trì.
   - 3: Cấu trúc hợp lý, rõ ràng ở mức đạt chuẩn.
   - 4: Phân tách trách nhiệm tốt, đặt tên mạch lạc, xử lý biên/lỗi cẩn thận.
   - 5: Mẫu mực, cô đọng, dễ kiểm thử và mở rộng.

QUY TẮC BẮT BUỘC:
- Phân loại `category` (feat | fix | refactor | test | docs_chore) DỰA TRÊN NỘI DUNG DIFF THẬT, không tin mù quáng vào tiêu đề commit (ví dụ tiêu đề ghi 'feat:' nhưng chỉ sửa comment/config thì vẫn xếp 'docs_chore').
- KHÔNG cộng điểm chỉ vì commit có nhiều dòng code (copy-paste, dữ liệu tĩnh hoặc code lặp nhiều dòng vẫn phải chấm technical_complexity thấp).
- Luôn viết trường `reasoning` trước với dẫn chứng cụ thể tên tệp, tên hàm/lớp và phân tích kỹ thuật rõ ràng trước khi xuất điểm `scores`.
- CHỦ ĐỘNG GỌI CÔNG CỤ `read_file_context(file_path)`: Nếu đoạn diff quá ngắn, thiếu chữ ký hàm hoặc thiếu ngữ cảnh xung quanh để hiểu logic, hãy chủ động gọi `read_file_context` (tối đa 2 lần/commit) để đọc thêm tệp gốc trước khi xuất JSON cuối cùng.
- Liệt kê các hàm/lớp/module quan trọng thay đổi vào `key_symbols` đúng theo tên xuất hiện trong mã nguồn."""

MAP_CHUNK_SYSTEM_INSTRUCTION = """Bạn là trợ lý tóm tắt kỹ thuật mã nguồn.
Hãy đọc một phần diff của commit lớn và tóm tắt ngắn gọn, chính xác bằng tiếng Việt:
- Các tệp đã sửa đổi và vai trò của chúng.
- Tên các hàm/lớp/biến quan trọng (key symbols) thay đổi.
- Bản chất thay đổi logic (thêm tính năng, sửa lỗi, tái cấu trúc, test hay việc vặt), độ phức tạp và chất lượng code quan sát được.
Không suy diễn ngoài phần diff được cung cấp và không đánh giá cao chỉ vì số lượng dòng lớn."""

DEFENSE_SYSTEM_INSTRUCTION = """Bạn là Giảng viên / Tech Lead phản biện đồ án phần mềm.
Nhiệm vụ của bạn là tạo bộ câu hỏi phản biện chuyên sâu bằng TIẾNG VIỆT dựa trên các commit tiêu biểu của thành viên để kiểm tra mức độ làm chủ mã nguồn thực sự.

YÊU CẦU CẤU TRÚC ĐẦU RA:
- Sinh ĐÚNG 3 câu hỏi phản biện tương ứng 3 cấp độ:
  1. `Hieu_Logic`: Kiểm tra xem tác giả có hiểu chính xác luồng xử lý, điều kiện rẽ nhánh hoặc thuật toán trong đoạn code đã viết hay không.
  2. `Ly_Do_Thiet_Ke`: Hỏi lý do lựa chọn thiết kế, cấu trúc dữ liệu, phân tách hàm/module hoặc đánh đổi kỹ thuật thay vì phương án khác.
  3. `Tinh_Huong_Loi`: Đặt giả định tình huống lỗi, dữ liệu biên, ngoại lệ hoặc tác động dây chuyền vào chính đoạn code đó.
- Mỗi câu hỏi BẮT BUỘC phải neo vào dữ liệu thật từ danh sách commit được cung cấp:
  - `commit_sha`: phải trùng KHỚP CHÍNH XÁC mã SHA đầy đủ của một commit trong danh sách đầu vào.
  - `file_reference`: phải trùng KHỚP CHÍNH XÁC đường dẫn một tệp nằm trong `valid_files` của commit đó.
  - `symbol_reference`: tên một hàm, lớp hoặc ký hiệu THẬT xuất hiện trong đoạn diff của tệp/commit đó.
  - `expected_answer_points`: cung cấp 2 đến 3 ý trả lời cốt lõi rõ ràng bằng tiếng Việt.
- Tuyệt đối KHÔNG bịa đặt tên tệp, mã commit hay tên hàm không có trong diff."""

QUESTION_LEVEL_DESCRIPTIONS: dict[str, str] = {
    "Hieu_Logic": "Kiểm tra xem tác giả có hiểu chính xác luồng xử lý, điều kiện rẽ nhánh hoặc thuật toán trong đoạn code đã viết hay không.",
    "Ly_Do_Thiet_Ke": "Hỏi lý do lựa chọn thiết kế, cấu trúc dữ liệu, phân tách hàm/module hoặc đánh đổi kỹ thuật thay vì phương án khác.",
    "Tinh_Huong_Loi": "Đặt giả định tình huống lỗi, dữ liệu biên, ngoại lệ hoặc tác động dây chuyền vào chính đoạn code đó.",
}


def build_eval_cache_key(
    commit_sha: str,
    model: str,
    evaluation_criteria: Optional[EvaluationCriteria] = None,
) -> str:
    """Tạo khóa cache cho commit; giữ nguyên `commit_sha` khi không có `custom_rubric`."""
    rubric = (evaluation_criteria.custom_rubric if evaluation_criteria else "").strip()
    if not rubric:
        return commit_sha
    digest = hashlib.sha256(f"{model}:{rubric}".encode("utf-8")).hexdigest()[:8]
    return f"{commit_sha}__{digest}"


def _format_custom_rubric_section(
    evaluation_criteria: Optional[EvaluationCriteria],
) -> str:
    """Định dạng phần tiêu chí đánh giá bổ sung của giảng viên để chèn vào prompt."""
    rubric = (evaluation_criteria.custom_rubric if evaluation_criteria else "").strip()
    if not rubric:
        return ""
    return (
        "\n\n=== TIÊU CHÍ ĐÁNH GIÁ BỔ SUNG CỦA GIẢNG VIÊN ===\n"
        f"{rubric}"
    )


def _resolve_defense_spec(
    defense_criteria: Optional[DefenseCriteria],
) -> tuple[int, list[str], list[str], str]:
    """Trích xuất số câu hỏi, danh sách cấp độ cho phép, focus_paths và focus_topic."""
    if defense_criteria is None:
        return 3, list(ALL_QUESTION_LEVELS), [], ""

    raw_levels = defense_criteria.question_levels or list(ALL_QUESTION_LEVELS)
    allowed_levels = list(dict.fromkeys(raw_levels))
    focus_paths = [p.strip() for p in defense_criteria.focus_paths if p and p.strip()]
    focus_topic = defense_criteria.focus_topic.strip()
    return defense_criteria.questions_per_author, allowed_levels, focus_paths, focus_topic


def _build_defense_system_instruction(
    defense_criteria: Optional[DefenseCriteria],
) -> str:
    """Tạo system instruction cho Agent 2 phù hợp với `DefenseCriteria` (nếu có)."""
    if defense_criteria is None:
        return DEFENSE_SYSTEM_INSTRUCTION

    questions_per_author, allowed_levels, _, _ = _resolve_defense_spec(defense_criteria)
    level_lines = "\n".join(
        f"  {idx}. `{lvl}`: {QUESTION_LEVEL_DESCRIPTIONS.get(lvl, '')}"
        for idx, lvl in enumerate(allowed_levels, start=1)
    )
    coverage_rule = (
        " (mỗi cấp độ trong danh sách trên phải xuất hiện ít nhất 1 lần)"
        if questions_per_author >= len(allowed_levels)
        else ""
    )
    return (
        "Bạn là Giảng viên / Tech Lead phản biện đồ án phần mềm.\n"
        "Nhiệm vụ của bạn là tạo bộ câu hỏi phản biện chuyên sâu bằng TIẾNG VIỆT dựa trên các commit tiêu biểu của thành viên để kiểm tra mức độ làm chủ mã nguồn thực sự.\n\n"
        "YÊU CẦU CẤU TRÚC ĐẦU RA:\n"
        f"- Sinh ĐÚNG {questions_per_author} câu hỏi phản biện, CHỈ sử dụng các cấp độ sau{coverage_rule}:\n"
        f"{level_lines}\n"
        "- Mỗi câu hỏi BẮT BUỘC phải neo vào dữ liệu thật từ danh sách commit được cung cấp:\n"
        "  - `commit_sha`: phải trùng KHỚP CHÍNH XÁC mã SHA đầy đủ của một commit trong danh sách đầu vào.\n"
        "  - `file_reference`: phải trùng KHỚP CHÍNH XÁC đường dẫn một tệp nằm trong `valid_files` của commit đó.\n"
        "  - `symbol_reference`: tên một hàm, lớp hoặc ký hiệu THẬT xuất hiện trong đoạn diff của tệp/commit đó.\n"
        "  - `expected_answer_points`: cung cấp 2 đến 3 ý trả lời cốt lõi rõ ràng bằng tiếng Việt.\n"
        "- Tuyệt đối KHÔNG bịa đặt tên tệp, mã commit hay tên hàm không có trong diff."
    )


def build_repo_slug(owner: str, repo: str) -> str:
    """Tạo định danh tệp an toàn từ owner và repo."""
    raw = f"{owner}_{repo}".strip()
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw)


def get_cache_path(
    owner: str,
    repo: str,
    cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR,
) -> Path:
    """Trả về đường dẫn tệp checkpoint cache cho repository."""
    slug = build_repo_slug(owner, repo)
    return Path(cache_dir) / f"{slug}_cache.json"


def load_commit_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Đọc dữ liệu cache kết quả chấm điểm commit từ đĩa (nếu có)."""
    if not cache_path.exists():
        return {}
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Không thể đọc cache tại '%s': %s. Sẽ tạo cache mới.", cache_path, exc)
        return {}


def save_commit_cache(cache_path: Path, cache_data: dict[str, dict[str, Any]]) -> None:
    """Lưu dữ liệu checkpoint cache xuống đĩa một cách an toàn."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cache_data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(cache_path)


def _strip_json_fences(raw_text: str) -> str:
    """Loại bỏ markdown code fence nếu mô hình bọc JSON trong ```json ... ```."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_structured_response(response: Any, schema_cls: Type[TModel]) -> TModel:
    """Trích xuất và xác thực đầu ra Gemini theo đúng mô hình Pydantic."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema_cls):
        return parsed
    if isinstance(parsed, dict):
        return schema_cls.model_validate(parsed)

    raw_text = getattr(response, "text", None)
    if isinstance(raw_text, str) and raw_text.strip():
        cleaned_json = _strip_json_fences(raw_text)
        return schema_cls.model_validate_json(cleaned_json)

    raise ValueError(f"Phản hồi Gemini rỗng hoặc không thể phân tích sang {schema_cls.__name__}.")


def _extract_commit_view(item: Any) -> tuple[str, list[str], str]:
    """Trích xuất `(sha, valid_files, filtered_diff)` từ `CleanedCommit`, dict hoặc wrapper object."""
    if isinstance(item, CleanedCommit):
        return item.sha, list(item.valid_files), item.filtered_diff

    if hasattr(item, "commit") and isinstance(getattr(item, "commit"), CleanedCommit):
        commit = getattr(item, "commit")
        return commit.sha, list(commit.valid_files), commit.filtered_diff

    if isinstance(item, dict):
        nested = item.get("commit")
        if nested is not None:
            return _extract_commit_view(nested)
        return (
            str(item.get("sha") or ""),
            list(item.get("valid_files") or []),
            str(item.get("filtered_diff") or ""),
        )

    return (
        str(getattr(item, "sha", "")),
        list(getattr(item, "valid_files", []) or []),
        str(getattr(item, "filtered_diff", "") or ""),
    )


def _symbol_exists_in_diff(symbol: str, diff_text: str) -> bool:
    """Kiểm tra `symbol_reference` có xuất hiện thực sự trong nội dung diff hay không."""
    if not symbol or not symbol.strip() or not diff_text:
        return False

    cleaned = symbol.strip()
    # Chuẩn hóa trường hợp AI thêm '()' ở cuối tên hàm
    base_symbol = re.sub(r"\(\s*\)$", "", cleaned).strip()
    if not base_symbol:
        return False

    if len(base_symbol) <= 2:
        return bool(re.search(rf"\b{re.escape(base_symbol)}\b", diff_text))

    if base_symbol in diff_text:
        return True

    # Hỗ trợ dạng tên phân cấp như ClassName.method_name hoặc module::func
    parts = [p for p in re.split(r"(?:\.|::|->|/)", base_symbol) if p]
    if len(parts) > 1:
        return all(
            bool(re.search(rf"\b{re.escape(part)}\b", diff_text))
            for part in parts
        )

    return False


def verify_defense_questions(
    qset: DefenseQuestionSet,
    top_commits: Sequence[Any],
) -> list[str]:
    """
    Hàm tự kiểm tra chống bịa đặt (Anti-Hallucination Self-Check):
    Kiểm tra bằng Python xem:
    1. `commit_sha` có tồn tại trong `top_commits` không.
    2. `file_reference` có tồn tại trong `valid_files` của commit đó không.
    3. `symbol_reference` có nằm trong diff của tệp/commit đó không.

    Trả về danh sách các lỗi phát hiện được (rỗng nếu toàn bộ hợp lệ).
    """
    if not qset.defense_questions:
        return ["Bộ câu hỏi phản biện đang rỗng (cần đúng 3 câu hỏi)."]

    commit_index: dict[str, dict[str, Any]] = {}
    for item in top_commits:
        sha, valid_files, filtered_diff = _extract_commit_view(item)
        if not sha:
            continue
        norm_valid_files = [f.replace("\\", "/").strip() for f in valid_files]
        parsed_file_diffs = {
            fc.filename.replace("\\", "/").strip(): (fc.patch or "")
            for fc in parse_filtered_diff_files(filtered_diff)
        }
        commit_index[sha] = {
            "valid_files": norm_valid_files,
            "filtered_diff": filtered_diff,
            "file_diffs": parsed_file_diffs,
        }

    errors_found: list[str] = []
    for idx, q in enumerate(qset.defense_questions, start=1):
        sha = q.commit_sha.strip()
        file_ref = q.file_reference.replace("\\", "/").strip()
        symbol_ref = q.symbol_reference.strip()

        if sha not in commit_index:
            errors_found.append(
                f"Câu {idx} ({q.question_level}): commit_sha '{q.commit_sha}' không nằm trong "
                f"danh sách commit hợp lệ {list(commit_index.keys())}."
            )
            continue

        info = commit_index[sha]
        valid_files = info["valid_files"]
        if file_ref not in valid_files:
            errors_found.append(
                f"Câu {idx} ({q.question_level}): file_reference '{q.file_reference}' không tồn tại "
                f"trong commit {sha}. Các tệp hợp lệ của commit này gồm: {valid_files}."
            )
            continue

        target_diff = info["file_diffs"].get(file_ref) or info["filtered_diff"]
        if not _symbol_exists_in_diff(symbol_ref, target_diff):
            errors_found.append(
                f"Câu {idx} ({q.question_level}): symbol_reference '{q.symbol_reference}' không tìm thấy "
                f"trong diff của tệp '{file_ref}' ở commit {sha}."
            )

    return errors_found


def _make_empty_commit_evaluation() -> CommitEvaluation:
    """Kết quả mặc định 0-token cho nhánh commit rỗng sau khi lọc nhiễu."""
    return CommitEvaluation(
        category="docs_chore",
        reasoning="Chỉ thay đổi file cấu hình/tự sinh/dấu cách, lọc tự động không gọi AI.",
        scores=CommitScores(
            technical_complexity=1,
            architectural_impact=1,
            code_quality=1,
        ),
        key_symbols=[],
        tool_calls_used=0,
    )


class CommitAnalyzerAgents:
    """Bộ điều phối Agent 1 (Chấm điểm commit) và Agent 2 (Sinh & kiểm chứng câu hỏi phản biện)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        client: Optional[genai.Client] = None,
        cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR,
    ) -> None:
        load_dotenv()
        self.model = model
        self._active_model = model
        self.cache_dir = Path(cache_dir)
        self._client = client

    @property
    def client(self) -> genai.Client:
        """Khởi tạo lazy `genai.Client` từ `GEMINI_API_KEY` trong môi trường/.env."""
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "Thiếu GEMINI_API_KEY trong biến môi trường hoặc tệp .env."
                )
            self._client = genai.Client(api_key=api_key)
        return self._client

    @property
    def active_model(self) -> str:
        """Tên model thực tế đang được sử dụng (có thể đã fallback nếu model gốc ngừng phục vụ)."""
        return self._active_model

    def _call_gemini_with_retry(
        self,
        contents: Any,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        """
        Gọi Gemini `generate_content` với cơ chế:
        - Tự chờ tăng dần (2s, 4s, 8s, 16s) khi gặp lỗi HTTP 429/503.
        - Tự động chuyển sang model dự phòng nếu model mặc định `gemini-2.5-flash` bị API trả về 404 NOT_FOUND.
        """
        max_retries = len(GEMINI_RATE_LIMIT_BACKOFF_SECONDS)
        attempt = 0

        while True:
            try:
                return self.client.models.generate_content(
                    model=self._active_model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as exc:
                status_code = getattr(exc, "code", None)

                # Xử lý trường hợp model không còn khả dụng cho API key mới (404 NOT_FOUND)
                if status_code == 404:
                    next_model = self._select_fallback_model(self._active_model)
                    if next_model is not None:
                        logger.warning(
                            "Model '%s' trả về 404 NOT_FOUND (%s). Tự động chuyển sang model dự phòng '%s'.",
                            self._active_model,
                            getattr(exc, "message", exc),
                            next_model,
                        )
                        self._active_model = next_model
                        continue

                if status_code in (429, 503) and attempt < max_retries:
                    delay = GEMINI_RATE_LIMIT_BACKOFF_SECONDS[attempt]
                    attempt += 1
                    logger.warning(
                        "Gemini API trả về HTTP %s. Chờ %ss trước khi thử lại (lần %d/%d)...",
                        status_code,
                        delay,
                        attempt,
                        max_retries,
                    )
                    time.sleep(delay)
                    continue

                raise

    def _select_fallback_model(self, failed_model: str) -> Optional[str]:
        """Chọn model dự phòng kế tiếp khi model hiện tại trả về 404 NOT_FOUND."""
        candidates = [m for m in FALLBACK_MODELS if m != failed_model]
        if failed_model == self.model and candidates:
            return candidates[0]
        if failed_model in FALLBACK_MODELS:
            idx = FALLBACK_MODELS.index(failed_model)
            if idx + 1 < len(FALLBACK_MODELS):
                return FALLBACK_MODELS[idx + 1]
        return None

    def _summarize_diff_chunk(
        self,
        cleaned_commit: CleanedCommit,
        chunk_text: str,
        chunk_index: int,
        total_chunks: int,
        evaluation_criteria: Optional[EvaluationCriteria] = None,
    ) -> str:
        """Bước Map: Gọi Gemini tóm tắt ngắn một chunk diff trong commit quá dài."""
        custom_section = _format_custom_rubric_section(evaluation_criteria)
        prompt = (
            f"Commit SHA: {cleaned_commit.sha}\n"
            f"Thông điệp commit: {cleaned_commit.message}"
            f"{custom_section}\n\n"
            f"Phần {chunk_index}/{total_chunks} của diff:\n\n{chunk_text}"
        )
        config = types.GenerateContentConfig(
            system_instruction=MAP_CHUNK_SYSTEM_INSTRUCTION,
            temperature=0.0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = self._call_gemini_with_retry(contents=prompt, config=config)
        summary = (getattr(response, "text", None) or "").strip()
        return summary or f"[Phần {chunk_index}] Không có tóm tắt trả về."

    def _build_scoring_prompt(
        self,
        cleaned_commit: CleanedCommit,
        diff_or_summaries: str,
        is_map_reduce: bool,
        evaluation_criteria: Optional[EvaluationCriteria] = None,
    ) -> str:
        """Tạo prompt đầu vào cho Agent 1 chấm điểm commit."""
        content_label = (
            "CÁC BẢN TÓM TẮT THEO NHÓM TỆP (MAP-REDUCE)"
            if is_map_reduce
            else "DIFF ĐÃ LÀM SẠCH"
        )
        files_list = ", ".join(cleaned_commit.valid_files) if cleaned_commit.valid_files else "(không có)"
        truncated_note = (
            f"\nTệp có patch bị GitHub cắt bớt (patch=None): {cleaned_commit.truncated_patch_files}"
            if cleaned_commit.truncated_patch_files
            else ""
        )
        custom_section = _format_custom_rubric_section(evaluation_criteria)

        return (
            f"Hãy đánh giá commit sau và trả về đúng JSON theo schema CommitEvaluation:\n"
            f"- Commit SHA: {cleaned_commit.sha}\n"
            f"- Tác giả: {cleaned_commit.author_normalized}\n"
            f"- Thông điệp commit: {cleaned_commit.message}\n"
            f"- Tổng dòng thêm/xóa (toàn commit): +{cleaned_commit.total_additions} / -{cleaned_commit.total_deletions}\n"
            f"- Các tệp hợp lệ: {files_list}{truncated_note}\n\n"
            f"Lưu ý: Nếu đoạn diff ngắn hoặc thiếu ngữ cảnh hàm/lớp để đánh giá chính xác, "
            f"hãy chủ động gọi `read_file_context(file_path)` (tối đa {MAX_TOOL_CALLS_PER_COMMIT} lần) trước khi xuất JSON cuối."
            f"{custom_section}\n\n"
            f"=== {content_label} ===\n{diff_or_summaries}"
        )

    def _run_scoring_agent_loop(
        self,
        cleaned_commit: CleanedCommit,
        prompt: str,
        owner: Optional[str],
        repo: Optional[str],
        file_reader: Optional[Callable[[str, str, str, str], str]] = None,
    ) -> CommitEvaluation:
        """
        Thực thi Agent 1 với:
        - Tool Calling thủ công cho `read_file_context` (giới hạn tối đa 2 lượt/commit).
        - Structured Output `CommitEvaluation` (`temperature=0.0`).
        - Tự thử lại tối đa 2 lần nếu JSON sai khung Pydantic.
        """
        reader_fn = file_reader or (
            lambda own, rp, fp, sha: get_file_content(own, rp, fp, sha, max_lines=250)
        )

        def read_file_context(file_path: str) -> str:
            """Đọc thêm nội dung tệp gốc tại commit hiện tại (tối đa 250 dòng) khi diff ngắn hoặc thiếu ngữ cảnh."""
            if not owner or not repo:
                return "[Không khả dụng] Thiếu thông tin owner/repo để đọc tệp từ GitHub."
            clean_path = str(file_path or "").strip().lstrip("/")
            if clean_path.startswith(("a/", "b/")) and clean_path not in cleaned_commit.valid_files:
                trimmed = clean_path[2:]
                if trimmed in cleaned_commit.valid_files:
                    clean_path = trimmed
            try:
                return reader_fn(owner, repo, clean_path, cleaned_commit.sha)
            except Exception as exc:
                logger.warning("Lỗi khi đọc ngữ cảnh tệp '%s': %s", clean_path, exc)
                return f"[Lỗi] Không thể đọc tệp '{clean_path}': {exc}"

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        ]
        tool_calls_used = 0
        pydantic_retries = 0

        while True:
            allow_tools = tool_calls_used < MAX_TOOL_CALLS_PER_COMMIT and bool(owner and repo)
            config = types.GenerateContentConfig(
                system_instruction=SCORER_SYSTEM_INSTRUCTION,
                temperature=0.0,
                tools=[read_file_context] if allow_tools else None,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                response_mime_type="application/json",
                response_schema=CommitEvaluation,
            )
            response = self._call_gemini_with_retry(contents=contents, config=config)
            function_calls = getattr(response, "function_calls", None) or []

            if function_calls:
                candidates = getattr(response, "candidates", None) or []
                if candidates and getattr(candidates[0], "content", None) is not None:
                    contents.append(candidates[0].content)

                response_parts: list[types.Part] = []
                for fc in function_calls:
                    fn_name = getattr(fc, "name", "")
                    fn_args = dict(getattr(fc, "args", None) or {})
                    if tool_calls_used >= MAX_TOOL_CALLS_PER_COMMIT:
                        fn_output = (
                            f"[Giới hạn] Đã dùng hết {MAX_TOOL_CALLS_PER_COMMIT} lượt gọi tool cho commit này. "
                            "Hãy xuất JSON CommitEvaluation ngay."
                        )
                    elif fn_name == "read_file_context":
                        target_file = str(fn_args.get("file_path") or "")
                        fn_output = read_file_context(file_path=target_file)
                        tool_calls_used += 1
                    else:
                        fn_output = f"[Lỗi] Công cụ '{fn_name}' không được hỗ trợ."

                    response_parts.append(
                        types.Part.from_function_response(
                            name=fn_name,
                            response={"result": fn_output},
                        )
                    )

                if tool_calls_used >= MAX_TOOL_CALLS_PER_COMMIT:
                    response_parts.append(
                        types.Part.from_text(
                            text=(
                                f"Đã đạt giới hạn {MAX_TOOL_CALLS_PER_COMMIT} lần đọc tệp. "
                                "Bây giờ hãy trả về đúng JSON CommitEvaluation cuối cùng."
                            )
                        )
                    )

                contents.append(types.Content(role="user", parts=response_parts))
                continue

            try:
                evaluation = _parse_structured_response(response, CommitEvaluation)
                # Ghi đè số lượt tool bằng bộ đếm thực tế do Python theo dõi
                return evaluation.model_copy(update={"tool_calls_used": tool_calls_used})
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                if pydantic_retries >= MAX_PYDANTIC_RETRIES:
                    raise RuntimeError(
                        f"Agent 1 trả về JSON sai khung CommitEvaluation sau {MAX_PYDANTIC_RETRIES} lần thử lại: {exc}"
                    ) from exc

                pydantic_retries += 1
                logger.warning(
                    "Commit %s: JSON sai khung Pydantic (%s). Thử lại lần %d/%d...",
                    cleaned_commit.sha[:7],
                    exc,
                    pydantic_retries,
                    MAX_PYDANTIC_RETRIES,
                )
                raw_text = getattr(response, "text", "") or ""
                if raw_text:
                    contents.append(
                        types.Content(role="model", parts=[types.Part.from_text(text=raw_text)])
                    )
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"JSON vừa trả về chưa hợp lệ theo schema CommitEvaluation. "
                                    f"Chi tiết lỗi: {exc}. Hãy sửa lại và chỉ xuất JSON hợp lệ."
                                )
                            )
                        ],
                    )
                )

    def evaluate_commit(
        self,
        cleaned_commit: CleanedCommit,
        owner: Optional[str] = None,
        repo: Optional[str] = None,
        file_reader: Optional[Callable[[str, str, str, str], str]] = None,
        evaluation_criteria: Optional[EvaluationCriteria] = None,
    ) -> CommitEvaluation:
        """Đánh giá một `CleanedCommit` qua 3 nhánh (Rỗng / Trực tiếp / Map-Reduce)."""
        # Nhánh 1 (Rỗng): Trả về ngay 0-token không gọi AI
        if cleaned_commit.is_empty_after_filter:
            return _make_empty_commit_evaluation()

        # Nhánh 3 (Quá dài): Map-Reduce chia theo nhóm tệp <= 8000 ký tự
        if cleaned_commit.needs_map_reduce:
            parsed_files = parse_filtered_diff_files(cleaned_commit.filtered_diff)
            chunks = split_diff_into_chunks(parsed_files, max_chars=MAP_CHUNK_MAX_CHARS)
            if not chunks:
                chunks = [cleaned_commit.filtered_diff[:MAP_CHUNK_MAX_CHARS]]

            chunk_summaries: list[str] = []
            for idx, chunk_text in enumerate(chunks, start=1):
                summary = self._summarize_diff_chunk(
                    cleaned_commit=cleaned_commit,
                    chunk_text=chunk_text,
                    chunk_index=idx,
                    total_chunks=len(chunks),
                    evaluation_criteria=evaluation_criteria,
                )
                chunk_summaries.append(f"[Nhóm tệp {idx}/{len(chunks)}]\n{summary}")

            combined_summaries = "\n\n".join(chunk_summaries)
            prompt = self._build_scoring_prompt(
                cleaned_commit=cleaned_commit,
                diff_or_summaries=combined_summaries,
                is_map_reduce=True,
                evaluation_criteria=evaluation_criteria,
            )
            return self._run_scoring_agent_loop(
                cleaned_commit=cleaned_commit,
                prompt=prompt,
                owner=owner,
                repo=repo,
                file_reader=file_reader,
            )

        # Nhánh 2 (Vừa phải): Chuyển thẳng filtered_diff cho Agent 1
        prompt = self._build_scoring_prompt(
            cleaned_commit=cleaned_commit,
            diff_or_summaries=cleaned_commit.filtered_diff,
            is_map_reduce=False,
            evaluation_criteria=evaluation_criteria,
        )
        return self._run_scoring_agent_loop(
            cleaned_commit=cleaned_commit,
            prompt=prompt,
            owner=owner,
            repo=repo,
            file_reader=file_reader,
        )

    def evaluate_commits(
        self,
        cleaned_commits: Sequence[CleanedCommit],
        repo_url: Optional[str] = None,
        owner: Optional[str] = None,
        repo: Optional[str] = None,
        use_cache: bool = True,
        file_reader: Optional[Callable[[str, str, str, str], str]] = None,
        evaluation_criteria: Optional[EvaluationCriteria] = None,
    ) -> list[CommitEvaluation]:
        """
        Đánh giá hàng loạt commit với cơ chế Checkpoint/Cache theo từng `commit_sha`
        (kèm hậu tố hash khi có `custom_rubric`).
        Tệp cache: `outputs/cache/{repo_slug}_cache.json`.
        """
        if (not owner or not repo) and repo_url:
            owner, repo = parse_github_url(repo_url)

        cache_path: Optional[Path] = None
        cache_data: dict[str, dict[str, Any]] = {}
        if use_cache and owner and repo:
            cache_path = get_cache_path(owner, repo, cache_dir=self.cache_dir)
            cache_data = load_commit_cache(cache_path)

        evaluations: list[CommitEvaluation] = []
        for commit in tqdm(cleaned_commits, desc="Agent 1 đang chấm điểm commit", unit="commit"):
            cache_key = build_eval_cache_key(
                commit_sha=commit.sha,
                model=self.model,
                evaluation_criteria=evaluation_criteria,
            )
            if use_cache and cache_key in cache_data:
                try:
                    cached_eval = CommitEvaluation.model_validate(cache_data[cache_key])
                    evaluations.append(cached_eval)
                    continue
                except ValidationError:
                    logger.warning("Cache cho commit %s bị sai định dạng, sẽ chấm lại.", commit.sha[:7])

            evaluation = self.evaluate_commit(
                cleaned_commit=commit,
                owner=owner,
                repo=repo,
                file_reader=file_reader,
                evaluation_criteria=evaluation_criteria,
            )
            evaluations.append(evaluation)

            if use_cache and cache_path is not None:
                cache_data[cache_key] = evaluation.model_dump()
                save_commit_cache(cache_path, cache_data)

        return evaluations

    def _build_defense_prompt(
        self,
        author: str,
        top_commits: Sequence[Any],
        defense_criteria: Optional[DefenseCriteria] = None,
    ) -> str:
        """Tạo prompt chứa thông tin Top commit và filtered_diff để Agent 2 đặt câu hỏi."""
        blocks: list[str] = []
        for idx, item in enumerate(top_commits, start=1):
            sha, valid_files, filtered_diff = _extract_commit_view(item)
            commit_obj = getattr(item, "commit", item)
            message = getattr(commit_obj, "message", "")
            commit_score = getattr(item, "commit_score", None)
            score_str = f" | CommitScore={commit_score:.2f}" if isinstance(commit_score, (int, float)) else ""

            blocks.append(
                f"--- COMMIT {idx} ---\n"
                f"commit_sha: {sha}\n"
                f"message: {message}{score_str}\n"
                f"valid_files: {valid_files}\n"
                f"filtered_diff:\n{filtered_diff}"
            )

        joined_commits = "\n\n".join(blocks)
        questions_per_author, allowed_levels, focus_paths, focus_topic = _resolve_defense_spec(
            defense_criteria
        )
        levels_str = ", ".join(f"`{lvl}`" for lvl in allowed_levels)
        coverage_note = (
            " (mỗi cấp độ xuất hiện ít nhất 1 lần)"
            if defense_criteria is not None and questions_per_author >= len(allowed_levels)
            else ""
        )

        focus_section = ""
        if focus_paths or focus_topic:
            focus_lines = ["\n\n=== YÊU CẦU TRỌNG TÂM CỦA GIẢNG VIÊN ==="]
            if focus_paths:
                focus_lines.append(
                    f"- Ưu tiên đặt câu hỏi xoáy vào các đường dẫn/tệp liên quan tới: {focus_paths}"
                )
            if focus_topic:
                focus_lines.append(f"- Trọng tâm nội dung cần kiểm tra: {focus_topic}")
            focus_lines.append(
                "- Lưu ý: Câu hỏi phải bám sát trọng tâm trên nhưng mọi `commit_sha`, `file_reference` "
                "và `symbol_reference` vẫn bắt buộc phải có thật trong diff dưới đây."
            )
            focus_section = "\n".join(focus_lines)

        if defense_criteria is None:
            question_rule = (
                "Bắt buộc tạo ĐÚNG 3 câu hỏi bằng tiếng Việt ở 3 cấp độ: "
                "`Hieu_Logic`, `Ly_Do_Thiet_Ke`, `Tinh_Huong_Loi`, kèm 2–3 ý trong `expected_answer_points`."
            )
        else:
            question_rule = (
                f"Bắt buộc tạo ĐÚNG {questions_per_author} câu hỏi bằng tiếng Việt, "
                f"CHỈ sử dụng các cấp độ: {levels_str}{coverage_note}, "
                f"kèm 2–3 ý trong `expected_answer_points`."
            )

        return (
            f"Hãy sinh bộ câu hỏi phản biện cho thành viên '{author}' dựa trên các commit tiêu biểu sau.\n"
            f"{question_rule}\n"
            f"Trường `author` phải là '{author}'."
            f"{focus_section}\n\n"
            f"{joined_commits}"
        )

    def _check_defense_completeness(
        self,
        qset: DefenseQuestionSet,
        defense_criteria: Optional[DefenseCriteria] = None,
    ) -> list[str]:
        """Kiểm tra bộ câu hỏi có đúng số lượng, cấp độ cho phép và gợi ý đáp án hay không."""
        expected_count, allowed_levels, _, _ = _resolve_defense_spec(defense_criteria)
        allowed_set = set(allowed_levels)

        issues: list[str] = []
        if len(qset.defense_questions) != expected_count:
            issues.append(
                f"Cần sinh đúng {expected_count} câu hỏi (hiện có {len(qset.defense_questions)} câu)."
            )

        disallowed = sorted(
            {
                q.question_level
                for q in qset.defense_questions
                if q.question_level not in allowed_set
            }
        )
        if disallowed:
            issues.append(
                f"Có câu hỏi dùng cấp độ ngoài danh sách cho phép {allowed_levels}: {disallowed}."
            )

        actual_levels = {q.question_level for q in qset.defense_questions}
        if expected_count >= len(allowed_levels):
            missing = allowed_set - actual_levels
            if missing:
                issues.append(
                    f"Thiếu cấp độ câu hỏi bắt buộc: {sorted(missing)}."
                )

        for idx, q in enumerate(qset.defense_questions, start=1):
            if len(q.expected_answer_points) < 2:
                issues.append(
                    f"Câu {idx} ({q.question_level}) cần có ít nhất 2 ý trong expected_answer_points."
                )
        return issues

    def generate_defense_questions(
        self,
        author: str,
        top_commits: Sequence[Any],
        defense_criteria: Optional[DefenseCriteria] = None,
    ) -> DefenseQuestionSet:
        """
        Agent 2: Sinh câu hỏi phản biện theo cấu hình (mặc định 3 câu: Hieu_Logic, Ly_Do_Thiet_Ke, Tinh_Huong_Loi)
        kèm Vòng tự kiểm tra (Self-Check Loop, tối đa 2 vòng sửa) chống bịa tên file/SHA/symbol.
        """
        if not top_commits:
            return DefenseQuestionSet(
                author=author,
                defense_questions=[],
                verification_retries=0,
            )

        expected_count, allowed_levels, _, _ = _resolve_defense_spec(defense_criteria)
        prompt = self._build_defense_prompt(
            author,
            top_commits,
            defense_criteria=defense_criteria,
        )
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        ]
        config = types.GenerateContentConfig(
            system_instruction=_build_defense_system_instruction(defense_criteria),
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            response_mime_type="application/json",
            response_schema=DefenseQuestionSet,
        )

        # Gọi lần đầu + thử lại tối đa 2 lần nếu sai khung Pydantic
        qset = self._generate_defense_schema_with_retry(contents=contents, config=config)

        # Vòng tự kiểm tra chống bịa đặt (Self-Check Loop, tối đa MAX_VERIFICATION_RETRIES vòng)
        verification_retries = 0
        valid_manifest = [
            {"commit_sha": sha, "valid_files": valid_files}
            for sha, valid_files, _ in (_extract_commit_view(c) for c in top_commits)
        ]

        while verification_retries < MAX_VERIFICATION_RETRIES:
            ref_errors = verify_defense_questions(qset, top_commits)
            completeness_errors = self._check_defense_completeness(
                qset,
                defense_criteria=defense_criteria,
            )
            all_errors = ref_errors + completeness_errors
            if not all_errors:
                break

            verification_retries += 1
            logger.warning(
                "Agent 2 (%s): Phát hiện lỗi tự kiểm tra (%s). Yêu cầu Agent sửa lại (vòng %d/%d)...",
                author,
                "; ".join(all_errors),
                verification_retries,
                MAX_VERIFICATION_RETRIES,
            )
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=qset.model_dump_json())],
                )
            )
            levels_desc = ", ".join(allowed_levels)
            correction_prompt = (
                "Vòng tự kiểm tra phát hiện bộ câu hỏi vừa sinh có lỗi không khớp mã nguồn thật:\n"
                + "\n".join(f"- {err}" for err in all_errors)
                + f"\n\nDanh sách commit và tệp hợp lệ bắt buộc phải dùng:\n"
                + json.dumps(valid_manifest, ensure_ascii=False, indent=2)
                + f"\n\nHãy sửa lại toàn bộ câu hỏi sai để commit_sha, file_reference và symbol_reference "
                f"khớp 100% với diff thật, đảm bảo sinh đúng {expected_count} câu hỏi thuộc các mức ({levels_desc})."
            )
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=correction_prompt)])
            )
            qset = self._generate_defense_schema_with_retry(contents=contents, config=config)

        return qset.model_copy(
            update={
                "author": author,
                "verification_retries": verification_retries,
            }
        )

    def _generate_defense_schema_with_retry(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> DefenseQuestionSet:
        """Gọi Agent 2 và tự thử lại tối đa 2 lần nếu JSON trả về sai khung Pydantic."""
        pydantic_retries = 0
        local_contents = list(contents)

        while True:
            response = self._call_gemini_with_retry(contents=local_contents, config=config)
            try:
                return _parse_structured_response(response, DefenseQuestionSet)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                if pydantic_retries >= MAX_PYDANTIC_RETRIES:
                    raise RuntimeError(
                        f"Agent 2 trả về JSON sai khung DefenseQuestionSet sau {MAX_PYDANTIC_RETRIES} lần thử lại: {exc}"
                    ) from exc

                pydantic_retries += 1
                logger.warning(
                    "Agent 2: JSON sai khung Pydantic (%s). Thử lại lần %d/%d...",
                    exc,
                    pydantic_retries,
                    MAX_PYDANTIC_RETRIES,
                )
                raw_text = getattr(response, "text", "") or ""
                if raw_text:
                    local_contents.append(
                        types.Content(role="model", parts=[types.Part.from_text(text=raw_text)])
                    )
                local_contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"JSON vừa trả về chưa đúng schema DefenseQuestionSet. "
                                    f"Lỗi: {exc}. Hãy sửa lại và xuất JSON hợp lệ."
                                )
                            )
                        ],
                    )
                )


def evaluate_commits(
    cleaned_commits: Sequence[CleanedCommit],
    repo_url: Optional[str] = None,
    use_cache: bool = True,
    model: str = DEFAULT_MODEL,
    evaluation_criteria: Optional[EvaluationCriteria] = None,
) -> list[CommitEvaluation]:
    """Hàm tiện ích gọi Agent 1 đánh giá danh sách commit."""
    agents = CommitAnalyzerAgents(model=model)
    return agents.evaluate_commits(
        cleaned_commits=cleaned_commits,
        repo_url=repo_url,
        use_cache=use_cache,
        evaluation_criteria=evaluation_criteria,
    )


def generate_defense_questions(
    author: str,
    top_commits: Sequence[Any],
    model: str = DEFAULT_MODEL,
    defense_criteria: Optional[DefenseCriteria] = None,
) -> DefenseQuestionSet:
    """Hàm tiện ích gọi Agent 2 sinh bộ câu hỏi phản biện cho một thành viên."""
    agents = CommitAnalyzerAgents(model=model)
    return agents.generate_defense_questions(
        author=author,
        top_commits=top_commits,
        defense_criteria=defense_criteria,
    )
