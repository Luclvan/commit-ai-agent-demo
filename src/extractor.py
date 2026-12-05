"""Tầng 1 (Extractor): Trích xuất dữ liệu commit và ngữ cảnh tệp từ GitHub REST API v3."""

import base64
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import quote, urlparse

import requests
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from src.models import FileChange, RawCommit

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
RATE_LIMIT_BACKOFF_SECONDS = (2, 4, 8)
REQUEST_TIMEOUT_SECONDS = 30

# Tải biến môi trường từ .env (nếu tồn tại)
load_dotenv()


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Đọc tệp cấu hình YAML mặc định của hệ thống."""
    target_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not target_path.exists():
        logger.warning("Không tìm thấy tệp cấu hình tại '%s'. Sử dụng cấu hình rỗng.", target_path)
        return {}

    with target_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _build_github_headers() -> dict[str, str]:
    """Tạo HTTP headers chuẩn cho GitHub REST API v3, tự động đính kèm GITHUB_TOKEN nếu có."""
    load_dotenv()
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "commit-ai-agent-demo",
    }
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        logger.warning(
            "Không tìm thấy GITHUB_TOKEN trong môi trường/.env. "
            "GitHub API chưa xác thực sẽ bị giới hạn 60 request/giờ."
        )
    return headers


def _github_get(
    session: requests.Session,
    url: str,
    headers: dict[str, str],
    params: Optional[dict[str, Any]] = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> requests.Response:
    """
    Thực hiện HTTP GET tới GitHub API với cơ chế tự chờ tăng dần (2s, 4s, 8s, tối đa 3 lần)
    khi gặp lỗi giới hạn tốc độ HTTP 403 hoặc 429.
    """
    max_retries = len(RATE_LIMIT_BACKOFF_SECONDS)
    for attempt in range(max_retries + 1):
        response = session.get(url, headers=headers, params=params, timeout=timeout)
        if response.status_code not in (403, 429):
            return response

        if attempt < max_retries:
            wait_seconds = RATE_LIMIT_BACKOFF_SECONDS[attempt]
            logger.warning(
                "GitHub API trả về HTTP %s cho '%s'. Đang chờ %ss trước khi thử lại (lần %d/%d)...",
                response.status_code,
                url,
                wait_seconds,
                attempt + 1,
                max_retries,
            )
            time.sleep(wait_seconds)
        else:
            logger.error(
                "GitHub API vẫn trả về HTTP %s sau %d lần thử lại cho '%s'.",
                response.status_code,
                max_retries,
                url,
            )
            response.raise_for_status()

    # Không thể chạm tới nhánh này, giữ lại để đảm bảo an toàn kiểu trả về
    raise RuntimeError("Lỗi không xác định khi gọi GitHub API.")


def parse_github_url(url: str) -> tuple[str, str]:
    """
    Tách (owner, repo) từ URL repository GitHub.

    Hỗ trợ các định dạng phổ biến:
    - https://github.com/owner/repo
    - https://github.com/owner/repo.git
    - https://github.com/owner/repo/tree/main
    - git@github.com:owner/repo.git
    """
    if not url or not isinstance(url, str):
        raise ValueError("URL repository GitHub không được rỗng.")

    cleaned = url.strip()

    # Hỗ trợ dạng SSH: git@github.com:owner/repo.git
    ssh_match = re.match(r"^git@github\.com:([^/]+)/([^/]+?)(?:\.git)?/?$", cleaned, re.IGNORECASE)
    if ssh_match:
        owner, repo = ssh_match.group(1).strip(), ssh_match.group(2).strip()
        if owner and repo:
            return owner, repo

    parsed = urlparse(cleaned)
    if parsed.scheme and parsed.netloc:
        host = parsed.netloc.lower()
        if host not in ("github.com", "www.github.com"):
            raise ValueError(f"URL không thuộc GitHub: '{url}'")
        path_parts = [part for part in parsed.path.split("/") if part]
    else:
        # Hỗ trợ trường hợp truyền dạng 'github.com/owner/repo' hoặc 'owner/repo'
        normalized = cleaned.removeprefix("github.com/").removeprefix("www.github.com/")
        path_parts = [part for part in normalized.split("/") if part]

    if len(path_parts) < 2:
        raise ValueError(f"Không thể tách owner/repo từ URL GitHub: '{url}'")

    owner = path_parts[0].strip()
    repo = path_parts[1].strip()
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        raise ValueError(f"Owner hoặc repo không hợp lệ trong URL: '{url}'")

    return owner, repo


def normalize_author(
    commit_payload: dict[str, Any],
    alias_map: Optional[dict[str, str]] = None,
) -> tuple[str, str]:
    """
    Chuẩn hóa tên tác giả theo 2 bước:
    1. Ưu tiên lấy `author.login` từ GitHub account (fallback sang tên/email trong Git commit).
    2. Đối chiếu với `author_alias_map` để gộp các tài khoản/tên/email trùng.

    Trả về tuple `(author_raw, author_normalized)`.
    """
    commit_info = commit_payload.get("commit") or {}
    git_author = commit_info.get("author") or {}
    github_author = commit_payload.get("author") or {}

    git_name = str(git_author.get("name") or "").strip()
    git_email = str(git_author.get("email") or "").strip()
    github_login = (
        str(github_author.get("login") or "").strip()
        if isinstance(github_author, dict)
        else ""
    )

    if git_name and git_email:
        author_raw = f"{git_name} <{git_email}>"
    else:
        author_raw = git_name or git_email or github_login or "Unknown"

    # Bước 1: Ưu tiên author.login; nếu chưa liên kết tài khoản GitHub thì dùng tên/email
    primary_identity = github_login or git_name or git_email or "Unknown"

    # Bước 2: Đối chiếu bảng alias không phân biệt hoa thường
    if alias_map:
        lookup_map = {
            str(k).strip().lower(): str(v).strip()
            for k, v in alias_map.items()
            if str(k).strip() and str(v).strip()
        }
        for candidate in (github_login, git_email, git_name, author_raw):
            if candidate:
                mapped = lookup_map.get(candidate.lower())
                if mapped:
                    return author_raw, mapped

    return author_raw, primary_identity


def fetch_commits(
    url: str,
    branch: Optional[str] = None,
    max_commits: int = 35,
    config_path: Optional[Union[str, Path]] = None,
    alias_map: Optional[dict[str, str]] = None,
) -> list[RawCommit]:
    """
    Trích xuất lịch sử commit từ GitHub REST API v3 có phân trang.

    - Tự động bỏ qua Merge Commit (`len(parents) > 1`) và in rõ số lượng đã bỏ qua.
    - Gọi endpoint chi tiết từng commit để lấy danh sách `files` và `patch`.
    - Nếu `patch` là `None`, ghi cảnh báo mà không làm dừng chương trình.
    - Chuẩn hóa tác giả theo 2 bước (`author.login` -> `author_alias_map`).
    """
    if max_commits <= 0:
        return []

    owner, repo = parse_github_url(url)
    if alias_map is None:
        config = load_config(config_path)
        raw_alias_map = config.get("author_alias_map") or {}
        alias_map = raw_alias_map if isinstance(raw_alias_map, dict) else {}

    headers = _build_github_headers()
    commits_list_url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/commits"

    candidate_summaries: list[dict[str, Any]] = []
    skipped_merge_count = 0
    page = 1
    per_page = 100

    with requests.Session() as session:
        # Bước A: Phân trang lấy danh sách commit và lọc bỏ Merge Commit
        while len(candidate_summaries) < max_commits:
            params: dict[str, Any] = {"per_page": per_page, "page": page}
            if branch:
                params["sha"] = branch

            response = _github_get(session, commits_list_url, headers=headers, params=params)
            if response.status_code == 409:
                logger.warning("Repository '%s/%s' hiện đang rỗng (HTTP 409).", owner, repo)
                break
            response.raise_for_status()

            page_items = response.json()
            if not isinstance(page_items, list) or not page_items:
                break

            for item in page_items:
                parents = item.get("parents") or []
                if len(parents) > 1:
                    skipped_merge_count += 1
                    continue

                candidate_summaries.append(item)
                if len(candidate_summaries) >= max_commits:
                    break

            if len(page_items) < per_page:
                break
            page += 1

        print(f"[Extractor] Đã bỏ qua {skipped_merge_count} Merge Commit (len(parents) > 1).")

        # Bước B: Gọi chi tiết từng commit để lấy files, patch và stats
        raw_commits: list[RawCommit] = []
        for summary in tqdm(candidate_summaries, desc="Đang tải chi tiết commit", unit="commit"):
            sha = summary["sha"]
            detail_url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/commits/{sha}"
            detail_resp = _github_get(session, detail_url, headers=headers)
            detail_resp.raise_for_status()
            detail = detail_resp.json()

            file_changes: list[FileChange] = []
            for file_item in detail.get("files") or []:
                filename = str(file_item.get("filename") or "")
                status = str(file_item.get("status") or "modified")
                patch = file_item.get("patch")

                if patch is None:
                    logger.warning(
                        "Commit %s: tệp '%s' (status=%s) có patch=None (tệp nhị phân hoặc diff quá lớn).",
                        sha[:7],
                        filename,
                        status,
                    )

                file_changes.append(
                    FileChange(
                        filename=filename,
                        status=status,
                        additions=int(file_item.get("additions") or 0),
                        deletions=int(file_item.get("deletions") or 0),
                        patch=patch,
                    )
                )

            commit_meta = detail.get("commit") or {}
            git_author = commit_meta.get("author") or {}
            git_committer = commit_meta.get("committer") or {}
            stats = detail.get("stats") or {}

            total_additions = int(
                stats.get("additions", sum(fc.additions for fc in file_changes))
            )
            total_deletions = int(
                stats.get("deletions", sum(fc.deletions for fc in file_changes))
            )
            commit_date = str(git_author.get("date") or git_committer.get("date") or "")
            message = str(commit_meta.get("message") or "")
            parent_count = len(detail.get("parents") or summary.get("parents") or [])

            author_raw, author_normalized = normalize_author(detail, alias_map=alias_map)

            raw_commits.append(
                RawCommit(
                    sha=sha,
                    author_raw=author_raw,
                    author_normalized=author_normalized,
                    date=commit_date,
                    message=message,
                    parent_count=parent_count,
                    total_additions=total_additions,
                    total_deletions=total_deletions,
                    files=file_changes,
                )
            )

    return raw_commits


def get_file_content(
    owner: str,
    repo: str,
    file_path: str,
    commit_sha: str,
    max_lines: int = 250,
) -> str:
    """
    Hàm công cụ (Tool) cho AI Agent đọc nội dung tệp tại một commit cụ thể.

    Gọi `GET /repos/{owner}/{repo}/contents/{file_path}?ref={commit_sha}`,
    giải mã nội dung base64 và giới hạn trả về tối đa `max_lines` dòng.
    """
    if max_lines <= 0:
        return ""

    clean_path = file_path.lstrip("/")
    encoded_path = quote(clean_path, safe="/")
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{encoded_path}"
    headers = _build_github_headers()

    with requests.Session() as session:
        response = _github_get(
            session,
            url,
            headers=headers,
            params={"ref": commit_sha},
        )

    if response.status_code == 404:
        return f"[Không tìm thấy] Tệp '{file_path}' không tồn tại tại commit {commit_sha}."

    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, list):
        return f"[Thư mục] '{file_path}' là một thư mục, không phải tệp văn bản."

    if not isinstance(payload, dict):
        return f"[Lỗi] Phản hồi không hợp lệ khi đọc tệp '{file_path}'."

    if payload.get("type") != "file":
        return f"[Bỏ qua] '{file_path}' có kiểu '{payload.get('type')}', không thể đọc nội dung."

    encoded_content = payload.get("content")
    encoding = payload.get("encoding")
    if encoded_content is None or encoding != "base64":
        return (
            f"[Không hỗ trợ] Không thể giải mã base64 cho tệp '{file_path}' "
            f"(encoding={encoding!r}, tệp có thể vượt giới hạn 1MB của Contents API)."
        )

    decoded_bytes = base64.b64decode(encoded_content.replace("\n", ""))
    text = decoded_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    return "\n".join(lines[:max_lines])
