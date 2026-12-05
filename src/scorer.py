"""Tầng 4a (Scorer): Tính CommitScore, tổng hợp đóng góp thành viên và phát hiện commit ngoại lai."""

from pathlib import Path
import statistics
from typing import Optional, Sequence, Union

from pydantic import BaseModel, Field

from src.extractor import load_config
from src.models import CleanedCommit, CommitEvaluation

DEFAULT_W_TYPE: dict[str, float] = {
    "feat": 1.2,
    "fix": 1.1,
    "refactor": 1.0,
    "test": 0.9,
    "docs_chore": 0.4,
}
DEFAULT_TOP_K_COMMITS = 3
ELIGIBLE_DEFENSE_CATEGORIES = ("feat", "fix", "refactor")


class ScoredCommit(BaseModel):
    """Commit đã được chấm điểm và quy đổi trọng số CommitScore."""

    commit: CleanedCommit
    evaluation: CommitEvaluation
    weight: float = Field(..., description="Trọng số W_type tương ứng với category")
    commit_score: float = Field(..., description="Điểm CommitScore_i theo công thức chuẩn")
    loc: int = Field(..., ge=0, description="Tổng LOC của commit (total_additions + total_deletions)")


class AuthorContribution(BaseModel):
    """Thống kê đóng góp của một thành viên để đối chiếu LOC và điểm AI."""

    author: str
    commit_count: int = Field(default=0, ge=0)
    non_empty_commit_count: int = Field(default=0, ge=0)
    total_additions: int = Field(default=0, ge=0)
    total_deletions: int = Field(default=0, ge=0)
    total_loc: int = Field(default=0, ge=0)
    total_score: float = Field(default=0.0, ge=0.0)
    commit_pct: float = Field(default=0.0, ge=0.0)
    loc_pct: float = Field(default=0.0, ge=0.0)
    ai_score_pct: float = Field(default=0.0, ge=0.0)
    ai_vs_loc_diff_pct: float = Field(default=0.0)
    tool_calls_used: int = Field(default=0, ge=0)
    category_counts: dict[str, int] = Field(default_factory=dict)


class OutlierCommit(BaseModel):
    """Thông tin một commit ngoại lai (Outlier)."""

    outlier_type: str
    sha: str
    author: str
    category: str
    loc: int
    commit_score: float
    message: str
    valid_files: list[str] = Field(default_factory=list)
    reasoning: str
    explanation: str


class OutlierSummary(BaseModel):
    """Cặp commit ngoại lai tiêu biểu của repository."""

    high_loc_low_score: Optional[OutlierCommit] = None
    low_loc_high_score: Optional[OutlierCommit] = None
    median_loc: float = 0.0
    median_commit_score: float = 0.0


class ScoringResult(BaseModel):
    """Kết quả tổng hợp toàn bộ Tầng 4a."""

    scored_commits: list[ScoredCommit] = Field(default_factory=list)
    author_contributions: list[AuthorContribution] = Field(default_factory=list)
    outliers: OutlierSummary = Field(default_factory=OutlierSummary)
    total_commits: int = 0
    total_loc: int = 0
    total_ai_score: float = 0.0
    total_tool_calls: int = 0


def resolve_w_type(
    config_path: Optional[Union[str, Path]] = None,
    w_type: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Đọc bảng trọng số `W_type` từ config.yaml hoặc dùng giá trị mặc định."""
    if w_type is not None:
        merged = dict(DEFAULT_W_TYPE)
        merged.update({str(k): float(v) for k, v in w_type.items()})
        return merged

    config = load_config(config_path)
    raw_weights = config.get("W_type") or {}
    merged = dict(DEFAULT_W_TYPE)
    if isinstance(raw_weights, dict):
        for k, v in raw_weights.items():
            merged[str(k)] = float(v)
    return merged


def compute_commit_score(
    evaluation: CommitEvaluation,
    w_type_map: Optional[dict[str, float]] = None,
) -> tuple[float, float]:
    """
    Tính điểm CommitScore_i theo công thức:
    CommitScore_i = W_type * (0.40 * C_tech + 0.35 * I_arch + 0.25 * Q_code)

    Trả về tuple `(weight, commit_score)`.
    """
    weights = w_type_map or DEFAULT_W_TYPE
    weight = float(weights.get(evaluation.category, DEFAULT_W_TYPE["docs_chore"]))
    raw_weighted = (
        0.40 * evaluation.scores.technical_complexity
        + 0.35 * evaluation.scores.architectural_impact
        + 0.25 * evaluation.scores.code_quality
    )
    commit_score = round(weight * raw_weighted, 4)
    return weight, commit_score


def select_top_commits_for_defense(
    scored_commits: Sequence[ScoredCommit],
    author: str,
    top_k: int = DEFAULT_TOP_K_COMMITS,
) -> list[ScoredCommit]:
    """
    Chọn tối đa Top-K commit của thành viên thỏa điều kiện:
    - Thuộc nhóm ['feat', 'fix', 'refactor']
    - `technical_complexity >= 3`
    - Không rỗng sau khi lọc
    - Sắp xếp theo `CommitScore` giảm dần.
    """
    if top_k <= 0:
        return []

    eligible = [
        sc
        for sc in scored_commits
        if sc.commit.author_normalized == author
        and not sc.commit.is_empty_after_filter
        and sc.evaluation.category in ELIGIBLE_DEFENSE_CATEGORIES
        and sc.evaluation.scores.technical_complexity >= 3
    ]
    eligible.sort(
        key=lambda sc: (
            sc.commit_score,
            sc.evaluation.scores.technical_complexity,
            sc.commit.date,
        ),
        reverse=True,
    )
    return eligible[:top_k]


def find_outlier_commits(scored_commits: Sequence[ScoredCommit]) -> OutlierSummary:
    """
    Tự động tìm 2 dạng commit ngoại lai (Outliers):
    1. Commit có LOC rất lớn nhưng điểm AI thấp (`high_loc_low_score`).
    2. Commit có LOC nhỏ nhưng điểm AI cao (`low_loc_high_score`).
    """
    if len(scored_commits) < 2:
        median_loc = float(scored_commits[0].loc) if scored_commits else 0.0
        median_score = float(scored_commits[0].commit_score) if scored_commits else 0.0
        return OutlierSummary(
            high_loc_low_score=None,
            low_loc_high_score=None,
            median_loc=round(median_loc, 2),
            median_commit_score=round(median_score, 4),
        )

    locs = sorted(sc.loc for sc in scored_commits)
    scores = sorted(sc.commit_score for sc in scored_commits)
    median_loc = float(statistics.median(locs))
    median_score = float(statistics.median(scores))
    q75_loc = float(locs[int(0.75 * (len(locs) - 1))])

    # Dạng 1: LOC rất lớn nhưng điểm AI thấp
    high_loc_candidates = [
        sc
        for sc in scored_commits
        if sc.loc > median_loc and sc.loc > 0 and sc.commit_score < median_score
    ]
    strict_high_loc = [sc for sc in high_loc_candidates if sc.loc >= q75_loc]
    pool_high_loc = strict_high_loc or high_loc_candidates

    high_loc_outlier: Optional[OutlierCommit] = None
    if pool_high_loc:
        best_high = max(
            pool_high_loc,
            key=lambda sc: (
                (sc.loc / max(median_loc, 1.0))
                * (max(median_score, 0.1) / max(sc.commit_score, 0.1))
            ),
        )
        high_loc_outlier = OutlierCommit(
            outlier_type="high_loc_low_score",
            sha=best_high.commit.sha,
            author=best_high.commit.author_normalized,
            category=best_high.evaluation.category,
            loc=best_high.loc,
            commit_score=best_high.commit_score,
            message=best_high.commit.message.splitlines()[0] if best_high.commit.message else "",
            valid_files=list(best_high.commit.valid_files),
            reasoning=best_high.evaluation.reasoning,
            explanation=(
                f"LOC={best_high.loc} vượt xa trung vị ({median_loc:.1f}), "
                f"nhưng CommitScore={best_high.commit_score:.2f} thấp hơn trung vị ({median_score:.2f})."
            ),
        )

    # Dạng 2: LOC nhỏ nhưng điểm AI cao
    low_loc_candidates = [
        sc
        for sc in scored_commits
        if not sc.commit.is_empty_after_filter
        and sc.loc <= median_loc
        and sc.loc > 0
        and sc.commit_score > median_score
        and (high_loc_outlier is None or sc.commit.sha != high_loc_outlier.sha)
    ]
    strict_low_loc = [
        sc for sc in low_loc_candidates if sc.evaluation.scores.technical_complexity >= 3
    ]
    pool_low_loc = strict_low_loc or low_loc_candidates

    low_loc_outlier: Optional[OutlierCommit] = None
    if pool_low_loc:
        best_low = max(
            pool_low_loc,
            key=lambda sc: (
                (sc.commit_score / max(median_score, 0.1))
                * (max(median_loc, 1.0) / max(sc.loc, 1.0))
            ),
        )
        low_loc_outlier = OutlierCommit(
            outlier_type="low_loc_high_score",
            sha=best_low.commit.sha,
            author=best_low.commit.author_normalized,
            category=best_low.evaluation.category,
            loc=best_low.loc,
            commit_score=best_low.commit_score,
            message=best_low.commit.message.splitlines()[0] if best_low.commit.message else "",
            valid_files=list(best_low.commit.valid_files),
            reasoning=best_low.evaluation.reasoning,
            explanation=(
                f"LOC={best_low.loc} nhỏ hơn/bằng trung vị ({median_loc:.1f}), "
                f"nhưng CommitScore={best_low.commit_score:.2f} vượt trung vị ({median_score:.2f})."
            ),
        )

    return OutlierSummary(
        high_loc_low_score=high_loc_outlier,
        low_loc_high_score=low_loc_outlier,
        median_loc=round(median_loc, 2),
        median_commit_score=round(median_score, 4),
    )


def score_and_aggregate(
    cleaned_commits: Sequence[CleanedCommit],
    evaluations: Sequence[CommitEvaluation],
    config_path: Optional[Union[str, Path]] = None,
    w_type: Optional[dict[str, float]] = None,
) -> ScoringResult:
    """
    Tính CommitScore cho từng commit, tổng hợp TotalScore_u / % điểm AI / % Commit / % LOC
    theo từng thành viên và phát hiện 2 commit ngoại lai.
    """
    if len(cleaned_commits) != len(evaluations):
        raise ValueError(
            f"Số lượng cleaned_commits ({len(cleaned_commits)}) phải khớp với evaluations ({len(evaluations)})."
        )

    w_type_map = resolve_w_type(config_path=config_path, w_type=w_type)

    scored_commits: list[ScoredCommit] = []
    author_buckets: dict[str, dict[str, object]] = {}
    total_loc_all = 0
    total_score_all = 0.0
    total_tool_calls = 0

    for commit, evaluation in zip(cleaned_commits, evaluations):
        weight, commit_score = compute_commit_score(evaluation, w_type_map=w_type_map)
        loc = commit.total_additions + commit.total_deletions

        scored_commits.append(
            ScoredCommit(
                commit=commit,
                evaluation=evaluation,
                weight=weight,
                commit_score=commit_score,
                loc=loc,
            )
        )

        total_loc_all += loc
        total_score_all += commit_score
        total_tool_calls += evaluation.tool_calls_used

        author = commit.author_normalized
        if author not in author_buckets:
            author_buckets[author] = {
                "commit_count": 0,
                "non_empty_commit_count": 0,
                "total_additions": 0,
                "total_deletions": 0,
                "total_loc": 0,
                "total_score": 0.0,
                "tool_calls_used": 0,
                "category_counts": {k: 0 for k in DEFAULT_W_TYPE},
            }

        bucket = author_buckets[author]
        bucket["commit_count"] = int(bucket["commit_count"]) + 1
        if not commit.is_empty_after_filter:
            bucket["non_empty_commit_count"] = int(bucket["non_empty_commit_count"]) + 1
        bucket["total_additions"] = int(bucket["total_additions"]) + commit.total_additions
        bucket["total_deletions"] = int(bucket["total_deletions"]) + commit.total_deletions
        bucket["total_loc"] = int(bucket["total_loc"]) + loc
        bucket["total_score"] = float(bucket["total_score"]) + commit_score
        bucket["tool_calls_used"] = int(bucket["tool_calls_used"]) + evaluation.tool_calls_used
        cat_counts = bucket["category_counts"]
        assert isinstance(cat_counts, dict)
        cat_counts[evaluation.category] = cat_counts.get(evaluation.category, 0) + 1

    total_commits_all = len(scored_commits)
    author_contributions: list[AuthorContribution] = []
    for author, bucket in author_buckets.items():
        c_count = int(bucket["commit_count"])
        a_loc = int(bucket["total_loc"])
        a_score = round(float(bucket["total_score"]), 4)

        commit_pct = round((c_count / total_commits_all * 100.0) if total_commits_all > 0 else 0.0, 2)
        loc_pct = round((a_loc / total_loc_all * 100.0) if total_loc_all > 0 else 0.0, 2)
        ai_score_pct = round((a_score / total_score_all * 100.0) if total_score_all > 0 else 0.0, 2)
        diff_pct = round(ai_score_pct - loc_pct, 2)

        author_contributions.append(
            AuthorContribution(
                author=author,
                commit_count=c_count,
                non_empty_commit_count=int(bucket["non_empty_commit_count"]),
                total_additions=int(bucket["total_additions"]),
                total_deletions=int(bucket["total_deletions"]),
                total_loc=a_loc,
                total_score=a_score,
                commit_pct=commit_pct,
                loc_pct=loc_pct,
                ai_score_pct=ai_score_pct,
                ai_vs_loc_diff_pct=diff_pct,
                tool_calls_used=int(bucket["tool_calls_used"]),
                category_counts=dict(bucket["category_counts"]),  # type: ignore[arg-type]
            )
        )

    author_contributions.sort(key=lambda item: item.total_score, reverse=True)
    outliers = find_outlier_commits(scored_commits)

    return ScoringResult(
        scored_commits=scored_commits,
        author_contributions=author_contributions,
        outliers=outliers,
        total_commits=total_commits_all,
        total_loc=total_loc_all,
        total_ai_score=round(total_score_all, 4),
        total_tool_calls=total_tool_calls,
    )
