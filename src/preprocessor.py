"""Tầng 2 (Preprocessor): Bộ lọc nhiễu 3 lớp và phân luồng xử lý diff 3 nhánh."""

from difflib import SequenceMatcher
from fnmatch import fnmatch
from pathlib import Path
import re
from typing import Any, Literal, Optional, Sequence, Union

from src.extractor import load_config
from src.models import CleanedCommit, FileChange, RawCommit

DEFAULT_MAX_DIFF_CHARS = 15000
DEFAULT_MAP_REDUCE_MAX_FILES = 10
DEFAULT_CHUNK_MAX_CHARS = 8000

# Mẫu tên tệp mã nguồn tự sinh (Lớp 2)
GENERATED_FILE_PATTERNS = (
    "*.g.dart",
    "*.freezed.dart",
    "*.pb.go",
)

# Dấu hiệu nhận biết tệp tự sinh trong nội dung patch (Lớp 2)
GENERATED_COMMENT_REGEX = re.compile(
    r"(?:GENERATED CODE - DO NOT MODIFY|AUTO-GENERATED)",
    re.IGNORECASE,
)

# Regex loại bỏ toàn bộ khoảng trắng/tab để phát hiện dòng chỉ đổi format (Lớp 3)
WHITESPACE_REGEX = re.compile(r"\s+")

# Định dạng tiêu đề phân tách từng tệp trong filtered_diff
FILE_HEADER_REGEX = re.compile(r"^=== FILE: (.+?) \(([^()]+)\) ===$")


def format_file_diff(filename: str, status: str, patch: str) -> str:
    """Định dạng khối diff của một tệp với tiêu đề rõ ràng."""
    return f"=== FILE: {filename} ({status}) ===\n{patch}"


def parse_filtered_diff_files(filtered_diff: str) -> list[FileChange]:
    """Tách chuỗi `filtered_diff` thành danh sách `FileChange` theo từng tệp để chia chunk Map-Reduce."""
    if not filtered_diff or not filtered_diff.strip():
        return []

    parsed_files: list[FileChange] = []
    current_filename: Optional[str] = None
    current_status = "modified"
    current_lines: list[str] = []

    for line in filtered_diff.splitlines():
        header_match = FILE_HEADER_REGEX.match(line)
        if header_match:
            if current_filename is not None:
                patch_text = "\n".join(current_lines).strip("\n")
                if patch_text:
                    parsed_files.append(
                        FileChange(
                            filename=current_filename,
                            status=current_status,
                            patch=patch_text,
                        )
                    )
            current_filename = header_match.group(1)
            current_status = header_match.group(2)
            current_lines = []
        else:
            current_lines.append(line)

    if current_filename is not None:
        patch_text = "\n".join(current_lines).strip("\n")
        if patch_text:
            parsed_files.append(
                FileChange(
                    filename=current_filename,
                    status=current_status,
                    patch=patch_text,
                )
            )

    return parsed_files


def is_blacklisted_file(filename: str, blacklist_patterns: Sequence[str]) -> bool:
    """
    Lớp 1: Kiểm tra tệp có thuộc danh sách rác/blacklist trong config.yaml hay không
    (file lock, thư mục build/dist/.dart_tool/node_modules/.vscode, ảnh/nhị phân...).
    """
    if not filename or not blacklist_patterns:
        return False

    norm_path = filename.replace("\\", "/").strip().lstrip("./").lower()
    if not norm_path:
        return False

    parts = [part for part in norm_path.split("/") if part]
    basename = parts[-1] if parts else norm_path

    for raw_pattern in blacklist_patterns:
        pattern = str(raw_pattern).replace("\\", "/").strip().lstrip("./").lower()
        if not pattern:
            continue

        # Hỗ trợ mẫu thư mục kết thúc bằng '/' (ví dụ: 'build/', '.dart_tool/', '.vscode/')
        if pattern.endswith("/"):
            dir_name = pattern.rstrip("/")
            if dir_name in parts[:-1] or fnmatch(norm_path, f"{dir_name}/*") or fnmatch(norm_path, f"*/{dir_name}/*"):
                return True
            continue

        if "/" not in pattern:
            if fnmatch(norm_path, pattern) or fnmatch(basename, pattern):
                return True
            continue

        # Mẫu chứa '/' (ví dụ: 'dist/*', '*/node_modules/*'): kiểm tra cả đường dẫn đầy đủ và subpath
        if fnmatch(norm_path, pattern):
            return True
        for idx in range(1, len(parts)):
            subpath = "/".join(parts[idx:])
            if fnmatch(subpath, pattern):
                return True

    return False


def is_generated_file(filename: str, patch: Optional[str] = None) -> bool:
    """
    Lớp 2: Kiểm tra tệp có phải mã nguồn tự sinh hay không
    (*.g.dart, *.freezed.dart, *.pb.go hoặc patch chứa 'GENERATED CODE - DO NOT MODIFY' / 'AUTO-GENERATED').
    """
    norm_path = (filename or "").replace("\\", "/").strip().lower()
    basename = norm_path.split("/")[-1] if norm_path else ""

    if any(fnmatch(basename, pat) or fnmatch(norm_path, pat) for pat in GENERATED_FILE_PATTERNS):
        return True

    if patch:
        for line in patch.splitlines():
            if GENERATED_COMMENT_REGEX.search(line):
                return True

    return False


def _filter_hunk_whitespace_lines(hunk_lines: list[str]) -> list[str]:
    """
    Loại bỏ các cặp dòng xóa (-) và thêm (+) liền kề theo block trong một hunk
    mà khi xóa hết khoảng trắng/tab thì nội dung giống hệt nhau.
    """
    filtered: list[str] = []
    i = 0
    total = len(hunk_lines)

    while i < total:
        line = hunk_lines[i]
        if line.startswith("-"):
            minus_start = i
            while i < total and hunk_lines[i].startswith("-"):
                i += 1
            minus_block = hunk_lines[minus_start:i]

            plus_start = i
            while i < total and hunk_lines[i].startswith("+"):
                i += 1
            plus_block = hunk_lines[plus_start:i]

            if not plus_block:
                filtered.extend(minus_block)
                continue

            norm_minus = [WHITESPACE_REGEX.sub("", item[1:]) for item in minus_block]
            norm_plus = [WHITESPACE_REGEX.sub("", item[1:]) for item in plus_block]

            matcher = SequenceMatcher(None, norm_minus, norm_plus, autojunk=False)
            keep_minus = [True] * len(minus_block)
            keep_plus = [True] * len(plus_block)

            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    for idx in range(i1, i2):
                        keep_minus[idx] = False
                    for jdx in range(j1, j2):
                        keep_plus[jdx] = False

            for item, keep in zip(minus_block, keep_minus):
                if keep:
                    filtered.append(item)
            for item, keep in zip(plus_block, keep_plus):
                if keep:
                    filtered.append(item)
        else:
            filtered.append(line)
            i += 1

    return filtered


def filter_whitespace_only_diff(patch: str) -> str:
    """
    Lớp 3: Dùng Regex bỏ qua các cặp dòng xóa (-) và thêm (+) chỉ thay đổi khoảng trắng/tab.
    Các hunk không còn dòng thay đổi (+/-) thực sự sẽ bị loại bỏ hoàn toàn.
    """
    if not patch or not patch.strip():
        return ""

    lines = patch.splitlines()
    hunks: list[tuple[Optional[str], list[str]]] = []
    current_header: Optional[str] = None
    current_body: list[str] = []
    seen_hunk_header = False

    for line in lines:
        if line.startswith("@@"):
            if seen_hunk_header or current_body:
                hunks.append((current_header, current_body))
            current_header = line
            current_body = []
            seen_hunk_header = True
        else:
            # Bỏ qua header tệp unified diff (--- a/... / +++ b/...) trước hunk đầu tiên nếu có
            if not seen_hunk_header and (line.startswith("--- ") or line.startswith("+++ ")):
                continue
            current_body.append(line)

    if seen_hunk_header or current_body:
        hunks.append((current_header, current_body))

    kept_hunk_lines: list[str] = []
    for header, body in hunks:
        filtered_body = _filter_hunk_whitespace_lines(body)
        has_real_changes = any(l.startswith(("+", "-")) for l in filtered_body)
        if not has_real_changes:
            continue
        if header is not None:
            kept_hunk_lines.append(header)
        kept_hunk_lines.extend(filtered_body)

    return "\n".join(kept_hunk_lines)


def _normalize_chunk_item(
    item: Union[FileChange, dict[str, Any], tuple[str, str], tuple[str, str, str]],
) -> tuple[str, str, str]:
    """Chuẩn hóa phần tử đầu vào của `split_diff_into_chunks` về `(filename, status, patch)`."""
    if isinstance(item, FileChange):
        return item.filename, item.status, item.patch or ""
    if isinstance(item, dict):
        return (
            str(item.get("filename") or ""),
            str(item.get("status") or "modified"),
            str(item.get("patch") or ""),
        )
    if isinstance(item, tuple):
        if len(item) == 2:
            return str(item[0]), "modified", str(item[1] or "")
        if len(item) >= 3:
            return str(item[0]), str(item[1]), str(item[2] or "")
    raise TypeError(f"Kiểu phần tử file không hợp lệ trong split_diff_into_chunks: {type(item)!r}")


def _split_oversized_file_block(filename: str, status: str, patch: str, max_chars: int) -> list[str]:
    """Chia nhỏ một tệp có diff vượt quá `max_chars` theo từng dòng để đảm bảo giới hạn kích thước chunk."""
    lines = patch.splitlines()
    sub_chunks: list[str] = []
    current_lines: list[str] = []
    part_index = 1

    def make_header(idx: int) -> str:
        return f"=== FILE: {filename} ({status}, phần {idx}) ==="

    header = make_header(part_index)
    current_len = len(header)

    for line in lines:
        addition_len = 1 + len(line)  # +1 cho ký tự xuống dòng '\n'
        if current_lines and current_len + addition_len > max_chars:
            sub_chunks.append(header + "\n" + "\n".join(current_lines))
            part_index += 1
            header = make_header(part_index)
            current_lines = [line]
            current_len = len(header) + 1 + len(line)
        else:
            current_lines.append(line)
            current_len += addition_len

    if current_lines:
        sub_chunks.append(header + "\n" + "\n".join(current_lines))

    return sub_chunks


def split_diff_into_chunks(
    files: Sequence[Union[FileChange, dict[str, Any], tuple[str, str], tuple[str, str, str]]],
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
) -> list[str]:
    """
    Nhánh 3 (Map-Reduce): Chia nhỏ danh sách diff theo từng nhóm tệp sao cho mỗi chunk
    không vượt quá `max_chars` (mặc định 8000 ký tự) để Agent tóm tắt từng phần rồi gộp lại.
    """
    if max_chars <= 0:
        raise ValueError("max_chars phải lớn hơn 0.")

    chunks: list[str] = []
    current_blocks: list[str] = []
    current_len = 0

    for item in files:
        filename, status, patch = _normalize_chunk_item(item)
        if not patch or not patch.strip():
            continue

        block = (
            patch
            if patch.startswith("=== FILE: ")
            else format_file_diff(filename, status, patch)
        )

        # Trường hợp một tệp đơn lẻ đã lớn hơn max_chars -> tách nhỏ theo từng phần
        if len(block) > max_chars:
            if current_blocks:
                chunks.append("\n\n".join(current_blocks))
                current_blocks = []
                current_len = 0
            chunks.extend(_split_oversized_file_block(filename, status, patch, max_chars))
            continue

        separator_len = 2 if current_blocks else 0  # '\n\n'
        if current_blocks and current_len + separator_len + len(block) > max_chars:
            chunks.append("\n\n".join(current_blocks))
            current_blocks = [block]
            current_len = len(block)
        else:
            current_blocks.append(block)
            current_len += separator_len + len(block)

    if current_blocks:
        chunks.append("\n\n".join(current_blocks))

    return chunks


def get_commit_route(cleaned_commit: CleanedCommit) -> Literal["empty", "direct", "map_reduce"]:
    """Xác định nhánh xử lý cho commit đã làm sạch: rỗng, chấm trực tiếp, hoặc Map-Reduce."""
    if cleaned_commit.is_empty_after_filter:
        return "empty"
    if cleaned_commit.needs_map_reduce:
        return "map_reduce"
    return "direct"


def preprocess_commit(
    raw_commit: RawCommit,
    config_path: Optional[Union[str, Path]] = None,
    blacklist_patterns: Optional[Sequence[str]] = None,
    max_diff_chars: Optional[int] = None,
) -> CleanedCommit:
    """
    Áp dụng Bộ lọc nhiễu 3 lớp và phân luồng 3 nhánh cho một `RawCommit`:
    - Lớp 1: Loại bỏ tệp rác theo `blacklist_patterns` trong config.yaml.
    - Lớp 2: Loại bỏ tệp code tự sinh (`*.g.dart`, `*.freezed.dart`, `*.pb.go`, header tự sinh).
    - Lớp 3: Loại bỏ cặp dòng `-`/`+` chỉ đổi khoảng trắng/tab.
    - Phân nhánh: Rỗng (`is_empty_after_filter`), Vừa phải (chấm trực tiếp), Quá dài (`needs_map_reduce`).
    """
    if blacklist_patterns is None or max_diff_chars is None:
        config = load_config(config_path)
        if blacklist_patterns is None:
            raw_patterns = config.get("blacklist_patterns") or []
            blacklist_patterns = raw_patterns if isinstance(raw_patterns, list) else []
        if max_diff_chars is None:
            max_diff_chars = int(config.get("max_diff_chars", DEFAULT_MAX_DIFF_CHARS))

    raw_char_count = sum(len(f.patch) for f in raw_commit.files if f.patch)

    valid_files: list[str] = []
    skipped_files: list[str] = []
    truncated_patch_files: list[str] = []
    cleaned_blocks: list[str] = []

    for file_change in raw_commit.files:
        # Lớp 1: Bỏ file rác
        if is_blacklisted_file(file_change.filename, blacklist_patterns):
            skipped_files.append(file_change.filename)
            continue

        # Lớp 2: Bỏ file code tự sinh
        if is_generated_file(file_change.filename, file_change.patch):
            skipped_files.append(file_change.filename)
            continue

        # Kiểm tra patch bị None hoặc rỗng
        if file_change.patch is None:
            truncated_patch_files.append(file_change.filename)
            skipped_files.append(file_change.filename)
            continue

        if not file_change.patch.strip():
            skipped_files.append(file_change.filename)
            continue

        # Lớp 3: Bỏ dòng chỉ đổi dấu cách/tab
        cleaned_patch = filter_whitespace_only_diff(file_change.patch)
        if not cleaned_patch.strip():
            skipped_files.append(file_change.filename)
            continue

        valid_files.append(file_change.filename)
        cleaned_blocks.append(format_file_diff(file_change.filename, file_change.status, cleaned_patch))

    filtered_diff = "\n\n".join(cleaned_blocks)
    cleaned_char_count = len(filtered_diff)
    is_empty_after_filter = len(valid_files) == 0 or cleaned_char_count == 0
    needs_map_reduce = (not is_empty_after_filter) and (
        cleaned_char_count > max_diff_chars or len(valid_files) > DEFAULT_MAP_REDUCE_MAX_FILES
    )

    return CleanedCommit(
        sha=raw_commit.sha,
        author_raw=raw_commit.author_raw,
        author_normalized=raw_commit.author_normalized,
        date=raw_commit.date,
        message=raw_commit.message,
        parent_count=raw_commit.parent_count,
        total_additions=raw_commit.total_additions,
        total_deletions=raw_commit.total_deletions,
        filtered_diff=filtered_diff,
        valid_files=valid_files,
        raw_char_count=raw_char_count,
        cleaned_char_count=cleaned_char_count,
        is_empty_after_filter=is_empty_after_filter,
        needs_map_reduce=needs_map_reduce,
        skipped_files=skipped_files,
        truncated_patch_files=truncated_patch_files,
    )


def preprocess_commits(
    raw_commits: Sequence[RawCommit],
    config_path: Optional[Union[str, Path]] = None,
    blacklist_patterns: Optional[Sequence[str]] = None,
    max_diff_chars: Optional[int] = None,
) -> list[CleanedCommit]:
    """Tiền xử lý hàng loạt danh sách `RawCommit` bằng bộ lọc nhiễu 3 lớp."""
    config = load_config(config_path) if (blacklist_patterns is None or max_diff_chars is None) else {}
    resolved_patterns = (
        blacklist_patterns
        if blacklist_patterns is not None
        else (config.get("blacklist_patterns") or [])
    )
    resolved_max_chars = (
        max_diff_chars
        if max_diff_chars is not None
        else int(config.get("max_diff_chars", DEFAULT_MAX_DIFF_CHARS))
    )

    return [
        preprocess_commit(
            commit,
            blacklist_patterns=resolved_patterns,
            max_diff_chars=resolved_max_chars,
        )
        for commit in raw_commits
    ]
