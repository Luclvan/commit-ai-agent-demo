"""Các mô hình dữ liệu Pydantic v2 cho toàn bộ pipeline phân tích commit."""

from typing import Literal, Optional
from pydantic import BaseModel, Field

CommitCategory = Literal["feat", "fix", "refactor", "test", "docs_chore"]
QuestionLevel = Literal["Hieu_Logic", "Ly_Do_Thiet_Ke", "Tinh_Huong_Loi"]

ALL_COMMIT_CATEGORIES: tuple[CommitCategory, ...] = (
    "feat",
    "fix",
    "refactor",
    "test",
    "docs_chore",
)
DEFAULT_DEFENSE_CATEGORIES: tuple[CommitCategory, ...] = ("feat", "fix", "refactor")
ALL_QUESTION_LEVELS: tuple[QuestionLevel, ...] = (
    "Hieu_Logic",
    "Ly_Do_Thiet_Ke",
    "Tinh_Huong_Loi",
)
DEFAULT_SCORE_WEIGHTS: dict[str, float] = {
    "technical_complexity": 0.40,
    "architectural_impact": 0.35,
    "code_quality": 0.25,
}


class FileChange(BaseModel):
    """Thông tin thay đổi của một tệp trong commit."""

    filename: str = Field(..., description="Đường dẫn tương đối của tệp trong repository")
    status: str = Field(..., description="Trạng thái thay đổi (added, modified, removed, renamed, ...)")
    additions: int = Field(default=0, ge=0, description="Số dòng thêm mới trong tệp")
    deletions: int = Field(default=0, ge=0, description="Số dòng bị xóa trong tệp")
    patch: Optional[str] = Field(
        default=None,
        description="Nội dung unified diff của tệp (có thể None nếu tệp nhị phân hoặc diff quá lớn)",
    )


class CommitMetadata(BaseModel):
    """Thông tin metadata dùng chung giữa commit thô và commit đã làm sạch."""

    sha: str = Field(..., description="Mã hash SHA của commit")
    author_raw: str = Field(..., description="Thông tin tác giả gốc từ Git commit")
    author_normalized: str = Field(..., description="Tên định danh tác giả sau khi chuẩn hóa và gộp alias")
    date: str = Field(..., description="Thời điểm tạo commit theo chuẩn ISO 8601")
    message: str = Field(..., description="Nội dung thông điệp commit")
    parent_count: int = Field(default=1, ge=0, description="Số lượng commit cha (merge commit có > 1)")
    total_additions: int = Field(default=0, ge=0, description="Tổng số dòng thêm mới của commit")
    total_deletions: int = Field(default=0, ge=0, description="Tổng số dòng bị xóa của commit")


class RawCommit(CommitMetadata):
    """Commit thô trích xuất trực tiếp từ GitHub REST API v3."""

    files: list[FileChange] = Field(
        default_factory=list,
        description="Danh sách các tệp thay đổi kèm patch trong commit",
    )


class CleanedCommit(CommitMetadata):
    """Commit sau bước lọc nhiễu và chuẩn bị diff cho tầng AI Agent."""

    filtered_diff: str = Field(
        default="",
        description="Chuỗi diff sạch sau khi loại bỏ tệp blacklist và định dạng lại",
    )
    valid_files: list[str] = Field(
        default_factory=list,
        description="Danh sách đường dẫn các tệp hợp lệ giữ lại để phân tích",
    )
    raw_char_count: int = Field(default=0, ge=0, description="Tổng số ký tự patch ban đầu trước khi lọc")
    cleaned_char_count: int = Field(default=0, ge=0, description="Số ký tự của filtered_diff sau khi lọc")
    is_empty_after_filter: bool = Field(
        default=False,
        description="True nếu commit không còn nội dung code hợp lệ sau khi lọc nhiễu",
    )
    needs_map_reduce: bool = Field(
        default=False,
        description="True nếu cleaned_char_count vượt ngưỡng max_diff_chars cần chia nhỏ Map-Reduce",
    )
    skipped_files: list[str] = Field(
        default_factory=list,
        description="Danh sách tệp bị loại bỏ theo blacklist hoặc không có patch",
    )
    truncated_patch_files: list[str] = Field(
        default_factory=list,
        description="Danh sách tệp có patch bị GitHub API cắt bớt hoặc patch=None",
    )


class CommitScores(BaseModel):
    """Bộ điểm đánh giá kỹ thuật của một commit trên thang 1 đến 5."""

    technical_complexity: int = Field(
        ...,
        ge=1,
        le=5,
        description="Độ phức tạp kỹ thuật và thuật toán (1: rất đơn giản -> 5: rất phức tạp)",
    )
    architectural_impact: int = Field(
        ...,
        ge=1,
        le=5,
        description="Mức độ ảnh hưởng đến kiến trúc/luồng dữ liệu hệ thống (1 -> 5)",
    )
    code_quality: int = Field(
        ...,
        ge=1,
        le=5,
        description="Chất lượng mã nguồn, tính rõ ràng và khả năng bảo trì (1 -> 5)",
    )


class CommitEvaluation(BaseModel):
    """Kết quả phân loại và chấm điểm commit do AI Agent thực hiện."""

    category: CommitCategory = Field(
        ...,
        description="Nhóm phân loại chính của commit",
    )
    # Đặt reasoning trước scores để ép mô hình suy luận/giải thích trước khi xuất điểm số
    reasoning: str = Field(
        ...,
        description="Phân tích chi tiết bằng chứng kỹ thuật trong diff trước khi chấm điểm",
    )
    scores: CommitScores = Field(
        ...,
        description="Điểm đánh giá kỹ thuật dựa trên phần lập luận ở trên",
    )
    key_symbols: list[str] = Field(
        default_factory=list,
        description="Danh sách hàm, lớp hoặc module quan trọng bị thay đổi trong commit",
    )
    tool_calls_used: int = Field(
        default=0,
        ge=0,
        description="Số lần Agent gọi công cụ đọc thêm ngữ cảnh tệp từ GitHub",
    )


class DefenseQuestion(BaseModel):
    """Một câu hỏi phản biện mã nguồn gắn với commit, tệp và ký hiệu cụ thể."""

    question_level: QuestionLevel = Field(
        ...,
        description="Cấp độ câu hỏi: Hiểu logic, Lý do thiết kế hoặc Tình huống lỗi",
    )
    commit_sha: str = Field(..., description="SHA của commit làm căn cứ đặt câu hỏi")
    file_reference: str = Field(..., description="Đường dẫn tệp liên quan đến câu hỏi")
    symbol_reference: str = Field(..., description="Tên hàm/lớp/biến cụ thể được hỏi")
    question: str = Field(..., description="Nội dung câu hỏi phản biện dành cho tác giả commit")
    expected_answer_points: list[str] = Field(
        default_factory=list,
        description="Các ý trả lời cốt lõi kỳ vọng sinh viên/tác giả nêu được",
    )


class DefenseQuestionSet(BaseModel):
    """Bộ câu hỏi phản biện tổng hợp cho một tác giả."""

    author: str = Field(..., description="Tên tác giả đã chuẩn hóa")
    defense_questions: list[DefenseQuestion] = Field(
        default_factory=list,
        description="Danh sách câu hỏi phản biện theo các cấp độ",
    )
    verification_retries: int = Field(
        default=0,
        ge=0,
        description="Số lần Agent kiểm chứng yêu cầu sinh lại câu hỏi chưa đạt chuẩn",
    )


class EvaluationCriteria(BaseModel):
    """Tiêu chí đánh giá đóng góp do giảng viên tùy chỉnh."""

    allowed_categories: list[CommitCategory] = Field(
        default_factory=lambda: list(ALL_COMMIT_CATEGORIES),
        description="Các nhóm commit được phép tính vào tổng điểm đóng góp",
    )
    w_type: Optional[dict[str, float]] = Field(
        default=None,
        description="Bảng trọng số W_type tùy chỉnh theo loại commit (None nếu lấy từ config.yaml/mặc định)",
    )
    score_weights: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_SCORE_WEIGHTS),
        description="Trọng số 3 tiêu chí kỹ thuật (tự động chuẩn hóa về tổng 1.0 khi tính điểm)",
    )
    custom_rubric: str = Field(
        default="",
        description="Tiêu chí đánh giá bổ sung của giảng viên đưa vào prompt chấm điểm",
    )


class DefenseCriteria(BaseModel):
    """Tiêu chí đặt câu hỏi phản biện do giảng viên tùy chỉnh."""

    question_levels: list[QuestionLevel] = Field(
        default_factory=lambda: list(ALL_QUESTION_LEVELS),
        description="Các cấp độ câu hỏi phản biện được phép sinh",
    )
    questions_per_author: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Số lượng câu hỏi phản biện cần sinh cho mỗi thành viên (1-5)",
    )
    target_categories: list[CommitCategory] = Field(
        default_factory=lambda: list(DEFAULT_DEFENSE_CATEGORIES),
        description="Các nhóm commit mục tiêu để chọn commit tiêu biểu đặt câu hỏi",
    )
    focus_paths: list[str] = Field(
        default_factory=list,
        description="Danh sách từ khóa đường dẫn/thư mục/tệp ưu tiên đặt câu hỏi",
    )
    focus_topic: str = Field(
        default="",
        description="Trọng tâm đặt câu hỏi do giảng viên nhập",
    )
