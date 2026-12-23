"""Tầng 4a (Scorer): Tính CommitScore, tổng hợp đóng góp thành viên và phát hiện commit ngoại lai."""

import math
from pathlib import Path
import statistics
from typing import Optional, Sequence, Union

from pydantic import BaseModel, Field

from src.extractor import load_config
from src.models import (
    CleanedCommit,
    CommitEvaluation,
    DEFAULT_DEFENSE_CATEGORIES,
    DEFAULT_SCORE_WEIGHTS,
    DefenseCriteria,
    EvaluationCriteria,
)

DEFAULT_W_TYPE: dict[str, float] = {
    "feat": 1.2,
    "fix": 1.1,
    "refactor": 1.0,
    "test": 0.9,
    "docs_chore": 0.4,
}
DEFAULT_TOP_K_COMMITS = 3
ELIGIBLE_DEFENSE_CATEGORIES = DEFAULT_DEFENSE_CATEGORIES


class ScoredCommit(BaseModel):
    """Commit đã được chấm điểm và quy đổi trọng số CommitScore."""

    commit: CleanedCommit
    evaluation: CommitEvaluation
    weight: float = Field(..., description="Trọng số W_type tương ứng với category")
    commit_score: float = Field(..., description="Điểm CommitScore_i theo công thức chuẩn")
    loc: int = Field(..., ge=0, description="Tổng LOC của commit (total_additions + total_deletions)")
    included_in_scoring: bool = Field(
        default=True,
        description="True nếu category của commit nằm trong allowed_categories được tính điểm",
    )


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


def normalize_score_weights(
    score_weights: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Chuẩn hóa bộ trọng số 3 tiêu chí kỹ thuật về tổng bằng 1.0."""
    if not score_weights:
        return dict(DEFAULT_SCORE_WEIGHTS)

    cleaned: dict[str, float] = {}
    for key in DEFAULT_SCORE_WEIGHTS:
        if key in score_weights:
            val = float(score_weights[key])
            cleaned[key] = val if (math.isfinite(val) and val > 0.0) else 0.0

    if not cleaned:
        return dict(DEFAULT_SCORE_WEIGHTS)

    normalized = {key: cleaned.get(key, 0.0) for key in DEFAULT_SCORE_WEIGHTS}
    total = sum(normalized.values())
    if total <= 0.0:
        return dict(DEFAULT_SCORE_WEIGHTS)

    return {key: val / total for key, val in normalized.items()}


def compute_commit_score(
    evaluation: CommitEvaluation,
    w_type_map: Optional[dict[str, float]] = None,
    score_weights: Optional[dict[str, float]] = None,
    allowed_categories: Optional[Sequence[str]] = None,
) -> tuple[float, float]:
    """
    Tính điểm CommitScore_i theo công thức:
    CommitScore_i = W_type * (w_tech * C_tech + w_arch * I_arch + w_qual * Q_code)

    Nếu `allowed_categories` được truyền vào và `evaluation.category` không thuộc danh sách,
    trả về `(0.0, 0.0)`.
    """
    if allowed_categories is not None and evaluation.category not in allowed_categories:
        return 0.0, 0.0

    weights = w_type_map or DEFAULT_W_TYPE
    weight = float(weights.get(evaluation.category, DEFAULT_W_TYPE["docs_chore"]))
    norm_scores = normalize_score_weights(score_weights)
    raw_weighted = (
        norm_scores["technical_complexity"] * evaluation.scores.technical_complexity
        + norm_scores["architectural_impact"] * evaluation.scores.architectural_impact
        + norm_scores["code_quality"] * evaluation.scores.code_quality
    )
    commit_score = round(weight * raw_weighted, 4)
    return weight, commit_score


def _matches_focus_paths(scored_commit: ScoredCommit, focus_patterns: Sequence[str]) -> bool:
    """Kiểm tra commit có ít nhất một tệp trong `valid_files` khớp với `focus_patterns` hay không."""
    if not focus_patterns:
        return False
    for file_path in scored_commit.commit.valid_files:
        norm_file = file_path.replace("\\", "/").lower()
        if any(pattern in norm_file for pattern in focus_patterns):
            return True
    return False


def select_top_commits_for_defense(
    scored_commits: Sequence[ScoredCommit],
    author: str,
    top_k: int = DEFAULT_TOP_K_COMMITS,
    defense_criteria: Optional[DefenseCriteria] = None,
) -> list[ScoredCommit]:
    """
    Chọn tối đa Top-K commit của thành viên để sinh câu hỏi phản biện:
    - Lọc theo `target_categories` (mặc định `['feat', 'fix', 'refactor']`).
    - Mặc định lọc `technical_complexity >= 3`; nếu có `defense_criteria` và danh sách bị rỗng,
      fallback sang các commit hợp lệ (`not is_empty_after_filter`) thuộc `target_categories`.
    - Nếu `focus_paths` không rỗng, ưu tiên xếp trước các commit có tệp khớp substring (không phân biệt hoa thường).
    - Sắp xếp giảm dần theo `CommitScore`.
    """
    if top_k <= 0:
        return []

    if defense_criteria is None:
        target_categories = set(ELIGIBLE_DEFENSE_CATEGORIES)
    else:
        target_categories = set(defense_criteria.target_categories)

    if not target_categories:
        return []

    base_pool = [
        sc
        for sc in scored_commits
        if sc.commit.author_normalized == author
        and not sc.commit.is_empty_after_filter
        and sc.evaluation.category in target_categories
    ]
    if not base_pool:
        return []

    eligible = [
        sc for sc in base_pool if sc.evaluation.scores.technical_complexity >= 3
    ]
    if not eligible and defense_criteria is not None:
        eligible = base_pool

    focus_patterns = (
        [
            p.replace("\\", "/").strip().lower()
            for p in defense_criteria.focus_paths
            if p and p.strip()
        ]
        if defense_criteria is not None
        else []
    )
    eligible.sort(
        key=lambda sc: (
            1 if _matches_focus_paths(sc, focus_patterns) else 0,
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
    evaluation_criteria: Optional[EvaluationCriteria] = None,
) -> ScoringResult:
    """
    Tính CommitScore cho từng commit, tổng hợp TotalScore_u / % điểm AI / % Commit / % LOC
    theo từng thành viên và phát hiện 2 commit ngoại lai.
    """
    if len(cleaned_commits) != len(evaluations):
        raise ValueError(
            f"Số lượng cleaned_commits ({len(cleaned_commits)}) phải khớp với evaluations ({len(evaluations)})."
        )

    effective_w_type = (
        w_type
        if w_type is not None
        else (evaluation_criteria.w_type if evaluation_criteria is not None else None)
    )
    w_type_map = resolve_w_type(config_path=config_path, w_type=effective_w_type)
    score_weights = evaluation_criteria.score_weights if evaluation_criteria is not None else None
    allowed_categories = (
        evaluation_criteria.allowed_categories if evaluation_criteria is not None else None
    )
    allowed_set = set(allowed_categories) if allowed_categories is not None else None

    scored_commits: list[ScoredCommit] = []
    author_buckets: dict[str, dict[str, object]] = {}
    total_loc_all = 0
    total_score_all = 0.0
    total_tool_calls = 0

    for commit, evaluation in zip(cleaned_commits, evaluations):
        included_in_scoring = True if allowed_set is None else (evaluation.category in allowed_set)
        weight, commit_score = compute_commit_score(
            evaluation,
            w_type_map=w_type_map,
            score_weights=score_weights,
            allowed_categories=allowed_categories,
        )
        loc = commit.total_additions + commit.total_deletions

        scored_commits.append(
            ScoredCommit(
                commit=commit,
                evaluation=evaluation,
                weight=weight,
                commit_score=commit_score,
                loc=loc,
                included_in_scoring=included_in_scoring,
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
