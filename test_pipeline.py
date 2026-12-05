"""Kiểm thử toàn diện Tầng 3, 4, 5 (agents.py, scorer.py, report.py, main.py)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors

import main as cli_main
from src.agents import (
    CommitAnalyzerAgents,
    get_cache_path,
    verify_defense_questions,
)
from src.models import (
    CleanedCommit,
    CommitEvaluation,
    CommitScores,
    DefenseQuestion,
    DefenseQuestionSet,
)
from src.report import export_reports
from src.scorer import (
    compute_commit_score,
    find_outlier_commits,
    score_and_aggregate,
    select_top_commits_for_defense,
)


def make_cleaned_commit(
    sha: str,
    author: str = "dev1",
    additions: int = 20,
    deletions: int = 5,
    valid_files: list[str] | None = None,
    filtered_diff: str = "",
    is_empty: bool = False,
    needs_map_reduce: bool = False,
    message: str = "feat: implement feature",
) -> CleanedCommit:
    """Tạo đối tượng CleanedCommit mẫu phục vụ kiểm thử."""
    files = valid_files if valid_files is not None else ([] if is_empty else ["src/app.py"])
    diff = (
        filtered_diff
        if filtered_diff or is_empty
        else "=== FILE: src/app.py (modified) ===\n@@ -1,2 +1,3 @@\n+def process_data(x):\n+    return x * 2"
    )
    return CleanedCommit(
        sha=sha,
        author_raw=f"{author} <{author}@example.com>",
        author_normalized=author,
        date="2026-12-05T10:00:00Z",
        message=message,
        parent_count=1,
        total_additions=additions,
        total_deletions=deletions,
        filtered_diff=diff,
        valid_files=files,
        raw_char_count=len(diff),
        cleaned_char_count=len(diff),
        is_empty_after_filter=is_empty,
        needs_map_reduce=needs_map_reduce,
        skipped_files=[],
        truncated_patch_files=[],
    )


def make_mock_response(
    parsed: object = None,
    text: str = "",
    function_calls: list | None = None,
) -> MagicMock:
    """Tạo mock response cho `client.models.generate_content`."""
    resp = MagicMock()
    resp.parsed = parsed
    resp.text = text
    resp.function_calls = function_calls or []
    candidate = MagicMock()
    candidate.content = MagicMock()
    resp.candidates = [candidate]
    return resp


class TestAgentsModule(unittest.TestCase):
    """Kiểm thử Agent 1 (Chấm điểm, Tool Calling, Map-Reduce, Cache, Retry) và Agent 2 (Self-Check)."""

    def test_empty_commit_skips_ai_call(self) -> None:
        mock_client = MagicMock()
        agents = CommitAnalyzerAgents(client=mock_client)
        empty_commit = make_cleaned_commit(sha="empty01", is_empty=True, additions=0, deletions=0)

        ev = agents.evaluate_commit(empty_commit, owner="org", repo="repo")
        mock_client.models.generate_content.assert_not_called()
        self.assertEqual(ev.category, "docs_chore")
        self.assertEqual(ev.scores.technical_complexity, 1)
        self.assertEqual(ev.scores.architectural_impact, 1)
        self.assertEqual(ev.scores.code_quality, 1)
        self.assertEqual(ev.tool_calls_used, 0)
        self.assertEqual(
            ev.reasoning,
            "Chỉ thay đổi file cấu hình/tự sinh/dấu cách, lọc tự động không gọi AI.",
        )

    def test_tool_calling_capped_at_2_and_counted(self) -> None:
        fc1 = MagicMock()
        fc1.name = "read_file_context"
        fc1.args = {"file_path": "src/app.py"}

        fc2 = MagicMock()
        fc2.name = "read_file_context"
        fc2.args = {"file_path": "src/utils.py"}

        final_eval = CommitEvaluation(
            category="fix",
            reasoning="Đã đọc thêm ngữ cảnh hai tệp và xác nhận sửa lỗi biên.",
            scores=CommitScores(technical_complexity=4, architectural_impact=3, code_quality=4),
            key_symbols=["process_data"],
            tool_calls_used=0,  # cố tình truyền 0 để kiểm tra Python ghi đè thành 2
        )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            make_mock_response(function_calls=[fc1]),
            make_mock_response(function_calls=[fc2]),
            make_mock_response(parsed=final_eval),
        ]

        reader_calls: list[tuple[str, str, str, str]] = []

        def fake_reader(owner: str, repo: str, path: str, sha: str) -> str:
            reader_calls.append((owner, repo, path, sha))
            return "def helper(): return True"

        agents = CommitAnalyzerAgents(client=mock_client)
        commit = make_cleaned_commit(sha="fix123", valid_files=["src/app.py", "src/utils.py"])
        ev = agents.evaluate_commit(commit, owner="org", repo="repo", file_reader=fake_reader)

        self.assertEqual(ev.tool_calls_used, 2)
        self.assertEqual(len(reader_calls), 2)
        self.assertEqual(reader_calls[0], ("org", "repo", "src/app.py", "fix123"))
        self.assertEqual(reader_calls[1], ("org", "repo", "src/utils.py", "fix123"))
        # Lượt gọi thứ 3 không được cấp tools nữa
        third_call_config = mock_client.models.generate_content.call_args_list[2].kwargs["config"]
        self.assertIsNone(third_call_config.tools)

    def test_map_reduce_branch(self) -> None:
        large_diff = (
            "=== FILE: src/a.py (modified) ===\n+" + ("a" * 5000)
            + "\n\n=== FILE: src/b.py (modified) ===\n+" + ("b" * 5000)
        )
        commit = make_cleaned_commit(
            sha="mr001",
            valid_files=["src/a.py", "src/b.py"],
            filtered_diff=large_diff,
            needs_map_reduce=True,
        )
        reduce_eval = CommitEvaluation(
            category="feat",
            reasoning="Tổng hợp từ 2 phần tóm tắt.",
            scores=CommitScores(technical_complexity=4, architectural_impact=4, code_quality=4),
            key_symbols=["ModuleA", "ModuleB"],
        )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            make_mock_response(text="Tóm tắt phần 1: thêm ModuleA"),
            make_mock_response(text="Tóm tắt phần 2: thêm ModuleB"),
            make_mock_response(parsed=reduce_eval),
        ]

        agents = CommitAnalyzerAgents(client=mock_client)
        ev = agents.evaluate_commit(commit, owner="org", repo="repo")
        self.assertEqual(mock_client.models.generate_content.call_count, 3)
        self.assertEqual(ev.category, "feat")
        self.assertEqual(ev.key_symbols, ["ModuleA", "ModuleB"])

    def test_checkpoint_cache_and_no_cache_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_client = MagicMock()
            eval_1 = CommitEvaluation(
                category="feat",
                reasoning="Thêm hàm mới.",
                scores=CommitScores(technical_complexity=3, architectural_impact=3, code_quality=4),
                key_symbols=["process_data"],
            )
            mock_client.models.generate_content.return_value = make_mock_response(parsed=eval_1)

            agents = CommitAnalyzerAgents(client=mock_client, cache_dir=tmpdir)
            commit = make_cleaned_commit(sha="cachesha1")

            # Lần 1 (use_cache=True): gọi API và lưu cache
            res1 = agents.evaluate_commits([commit], owner="org", repo="repo", use_cache=True)
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            cache_file = get_cache_path("org", "repo", cache_dir=tmpdir)
            self.assertTrue(cache_file.exists())

            # Lần 2 (use_cache=True): đọc cache, không gọi API
            res2 = agents.evaluate_commits([commit], owner="org", repo="repo", use_cache=True)
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            self.assertEqual(res1[0].reasoning, res2[0].reasoning)

            # Lần 3 (use_cache=False): bắt buộc gọi API lại để test độ ổn định
            agents.evaluate_commits([commit], owner="org", repo="repo", use_cache=False)
            self.assertEqual(mock_client.models.generate_content.call_count, 2)

    def test_retry_on_429_503_404_and_invalid_pydantic_json(self) -> None:
        mock_client = MagicMock()
        err_404 = errors.ClientError(404, {"error": {"message": "retired"}})
        err_429 = errors.ClientError(429, {"error": {"message": "rate limit"}})
        err_503 = errors.ServerError(503, {"error": {"message": "unavailable"}})

        valid_json = CommitEvaluation(
            category="refactor",
            reasoning="Tách hàm hợp lý.",
            scores=CommitScores(technical_complexity=3, architectural_impact=2, code_quality=5),
            key_symbols=["process_data"],
        ).model_dump_json()

        mock_client.models.generate_content.side_effect = [
            err_404,
            err_429,
            err_503,
            make_mock_response(text="{invalid json"),
            make_mock_response(text=valid_json),
        ]

        sleep_calls: list[int] = []
        agents = CommitAnalyzerAgents(client=mock_client)
        commit = make_cleaned_commit(sha="retry123")

        with patch("src.agents.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
            ev = agents.evaluate_commit(commit, owner="org", repo="repo")

        self.assertEqual(ev.category, "refactor")
        self.assertEqual(agents.active_model, "gemini-3.5-flash-lite")
        self.assertEqual(sleep_calls, [2, 4])

    def test_verify_defense_questions_and_self_check_retry_loop(self) -> None:
        top_commit = make_cleaned_commit(
            sha="sha_real_111",
            author="alice",
            valid_files=["src/auth.py"],
            filtered_diff=(
                "=== FILE: src/auth.py (modified) ===\n"
                "@@ -1,3 +1,5 @@\n"
                "+def verify_token(token: str) -> bool:\n"
                "+    if not token:\n"
                "+        raise ValueError('empty')\n"
                "+    return token.startswith('Bearer ')"
            ),
        )

        # Bộ câu hỏi lần 1 bị AI bịa file & symbol sai
        hallucinated_qset = DefenseQuestionSet(
            author="alice",
            defense_questions=[
                DefenseQuestion(
                    question_level="Hieu_Logic",
                    commit_sha="sha_real_111",
                    file_reference="src/fake_file.py",
                    symbol_reference="verify_token",
                    question="Câu hỏi 1?",
                    expected_answer_points=["Ý 1", "Ý 2"],
                ),
                DefenseQuestion(
                    question_level="Ly_Do_Thiet_Ke",
                    commit_sha="sha_real_111",
                    file_reference="src/auth.py",
                    symbol_reference="nonexistent_symbol",
                    question="Câu hỏi 2?",
                    expected_answer_points=["Ý 1", "Ý 2"],
                ),
                DefenseQuestion(
                    question_level="Tinh_Huong_Loi",
                    commit_sha="sha_real_111",
                    file_reference="src/auth.py",
                    symbol_reference="verify_token",
                    question="Câu hỏi 3?",
                    expected_answer_points=["Ý 1", "Ý 2"],
                ),
            ],
        )

        errors_detected = verify_defense_questions(hallucinated_qset, [top_commit])
        self.assertEqual(len(errors_detected), 2)
        self.assertIn("src/fake_file.py", errors_detected[0])
        self.assertIn("nonexistent_symbol", errors_detected[1])

        corrected_qset = DefenseQuestionSet(
            author="alice",
            defense_questions=[
                DefenseQuestion(
                    question_level="Hieu_Logic",
                    commit_sha="sha_real_111",
                    file_reference="src/auth.py",
                    symbol_reference="verify_token",
                    question="Hàm verify_token kiểm tra điều kiện gì?",
                    expected_answer_points=["Kiểm tra chuỗi rỗng", "Kiểm tra tiền tố Bearer"],
                ),
                DefenseQuestion(
                    question_level="Ly_Do_Thiet_Ke",
                    commit_sha="sha_real_111",
                    file_reference="src/auth.py",
                    symbol_reference="verify_token",
                    question="Tại sao chọn ném ValueError thay vì trả về False khi token rỗng?",
                    expected_answer_points=["Phân biệt lỗi đầu vào với token sai", "Dễ log và debug"],
                ),
                DefenseQuestion(
                    question_level="Tinh_Huong_Loi",
                    commit_sha="sha_real_111",
                    file_reference="src/auth.py",
                    symbol_reference="verify_token",
                    question="Điều gì xảy ra nếu header chứa 'bearer ' viết thường?",
                    expected_answer_points=["startswith phân biệt hoa thường", "Cần chuẩn hóa chữ thường trước"],
                ),
            ],
        )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            make_mock_response(parsed=hallucinated_qset),
            make_mock_response(parsed=corrected_qset),
        ]

        agents = CommitAnalyzerAgents(client=mock_client)
        final_qset = agents.generate_defense_questions("alice", [top_commit])
        self.assertEqual(final_qset.verification_retries, 1)
        self.assertEqual(verify_defense_questions(final_qset, [top_commit]), [])


class TestScorerReportAndCLI(unittest.TestCase):
    """Kiểm thử Tầng 4 (scorer.py), Tầng 5 (report.py) và CLI (main.py)."""

    def test_commit_score_formula_aggregation_top_k_and_outliers(self) -> None:
        # Commit 1: Alice, feat (1.2), LOC lớn=500 nhưng điểm thấp (1/1/1 -> 1.2)
        c1 = make_cleaned_commit(sha="c1", author="alice", additions=480, deletions=20)
        e1 = CommitEvaluation(
            category="feat",
            reasoning="Dữ liệu tĩnh lặp nhiều dòng.",
            scores=CommitScores(technical_complexity=1, architectural_impact=1, code_quality=1),
            key_symbols=[],
            tool_calls_used=0,
        )

        # Commit 2: Alice, fix (1.1), LOC nhỏ=12 nhưng điểm cao (5/4/4 -> 1.1*(2.0+1.4+1.0)=4.84)
        c2 = make_cleaned_commit(sha="c2", author="alice", additions=8, deletions=4)
        e2 = CommitEvaluation(
            category="fix",
            reasoning="Sửa race condition tinh gọn.",
            scores=CommitScores(technical_complexity=5, architectural_impact=4, code_quality=4),
            key_symbols=["lock_tx"],
            tool_calls_used=1,
        )

        # Commit 3: Bob, refactor (1.0), LOC=40, điểm trung bình (3/3/3 -> 3.0)
        c3 = make_cleaned_commit(sha="c3", author="bob", additions=25, deletions=15)
        e3 = CommitEvaluation(
            category="refactor",
            reasoning="Tách service.",
            scores=CommitScores(technical_complexity=3, architectural_impact=3, code_quality=3),
            key_symbols=["UserService"],
            tool_calls_used=1,
        )

        # Commit 4: Bob, docs_chore rỗng (0.4 * 1 = 0.4)
        c4 = make_cleaned_commit(sha="c4", author="bob", additions=20, deletions=10, is_empty=True)
        e4 = CommitEvaluation(
            category="docs_chore",
            reasoning="Chỉ thay đổi file cấu hình/tự sinh/dấu cách, lọc tự động không gọi AI.",
            scores=CommitScores(technical_complexity=1, architectural_impact=1, code_quality=1),
            key_symbols=[],
            tool_calls_used=0,
        )

        w, s2 = compute_commit_score(e2)
        self.assertAlmostEqual(w, 1.1)
        self.assertAlmostEqual(s2, 4.84, places=4)

        result = score_and_aggregate([c1, c2, c3, c4], [e1, e2, e3, e4])
        self.assertEqual(result.total_commits, 4)
        self.assertEqual(result.total_tool_calls, 2)

        # Kiểm tra Alice đứng đầu TotalScore (1.2 + 4.84 = 6.04) vs Bob (3.0 + 0.4 = 3.40)
        self.assertEqual(result.author_contributions[0].author, "alice")
        self.assertAlmostEqual(result.author_contributions[0].total_score, 6.04, places=4)
        self.assertAlmostEqual(result.author_contributions[1].total_score, 3.40, places=4)

        # Kiểm tra tổng % bằng ~100%
        self.assertAlmostEqual(sum(a.ai_score_pct for a in result.author_contributions), 100.0, places=1)
        self.assertAlmostEqual(sum(a.loc_pct for a in result.author_contributions), 100.0, places=1)
        self.assertAlmostEqual(sum(a.commit_pct for a in result.author_contributions), 100.0, places=1)

        # Kiểm tra 2 dạng Outliers
        outliers = find_outlier_commits(result.scored_commits)
        self.assertIsNotNone(outliers.high_loc_low_score)
        self.assertEqual(outliers.high_loc_low_score.sha, "c1")
        self.assertIsNotNone(outliers.low_loc_high_score)
        self.assertEqual(outliers.low_loc_high_score.sha, "c2")

        # Kiểm tra Top-K lọc technical_complexity >= 3 (c1 bị loại vì complexity=1)
        top_alice = select_top_commits_for_defense(result.scored_commits, "alice", top_k=3)
        self.assertEqual([sc.commit.sha for sc in top_alice], ["c2"])

        # Kiểm tra export_reports tạo report.json và report.md đầy đủ
        qsets = [
            DefenseQuestionSet(
                author="alice",
                verification_retries=1,
                defense_questions=[
                    DefenseQuestion(
                        question_level="Hieu_Logic",
                        commit_sha="c2",
                        file_reference="src/app.py",
                        symbol_reference="lock_tx",
                        question="Hàm lock_tx hoạt động ra sao?",
                        expected_answer_points=["Khóa giao dịch", "Giải phóng khóa ở finally"],
                    )
                ],
            )
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path, md_path = export_reports(
                repo_url="https://github.com/org/repo",
                owner="org",
                repo="repo",
                branch="main",
                model_used="gemini-2.5-flash",
                scoring_result=result,
                defense_question_sets=qsets,
                top_commits_by_author={"alice": ["c2"], "bob": ["c3"]},
                output_dir=tmpdir,
            )
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["total_tool_calls"], 2)
            self.assertEqual(payload["summary"]["total_verification_retries"], 1)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Bảng Đối Chiếu Đóng Góp", md_text)
            self.assertIn("Phát Hiện 2 Dạng Commit Ngoại Lai", md_text)
            self.assertIn("Bộ Câu Hỏi Phản Biện", md_text)
            self.assertIn("lock_tx", md_text)

    def test_cli_parse_args(self) -> None:
        args = cli_main.parse_args(
            ["--url", "https://github.com/octocat/Hello-World", "--max-commits", "35"]
        )
        self.assertEqual(args.url, "https://github.com/octocat/Hello-World")
        self.assertEqual(args.max_commits, 35)
        self.assertFalse(args.no_cache)

    def test_run_pipeline_end_to_end_mocked(self) -> None:
        from src.models import FileChange, RawCommit

        raw_commits = [
            RawCommit(
                sha="aaa1111",
                author_raw="Alice <alice@example.com>",
                author_normalized="alice",
                date="2026-12-05T10:00:00Z",
                message="feat: add calc",
                parent_count=1,
                total_additions=10,
                total_deletions=2,
                files=[
                    FileChange(
                        filename="src/calc.py",
                        status="modified",
                        additions=10,
                        deletions=2,
                        patch="@@ -1,2 +1,4 @@\n+def compute(x):\n+    return x + 1",
                    )
                ],
            )
        ]
        ev = CommitEvaluation(
            category="feat",
            reasoning="Thêm hàm compute rõ ràng.",
            scores=CommitScores(technical_complexity=3, architectural_impact=3, code_quality=4),
            key_symbols=["compute"],
            tool_calls_used=0,
        )
        qset = DefenseQuestionSet(
            author="alice",
            verification_retries=0,
            defense_questions=[
                DefenseQuestion(
                    question_level="Hieu_Logic",
                    commit_sha="aaa1111",
                    file_reference="src/calc.py",
                    symbol_reference="compute",
                    question="Hàm compute xử lý thế nào?",
                    expected_answer_points=["Nhận x", "Trả về x + 1"],
                ),
                DefenseQuestion(
                    question_level="Ly_Do_Thiet_Ke",
                    commit_sha="aaa1111",
                    file_reference="src/calc.py",
                    symbol_reference="compute",
                    question="Tại sao tách hàm compute?",
                    expected_answer_points=["Tái sử dụng", "Dễ test"],
                ),
                DefenseQuestion(
                    question_level="Tinh_Huong_Loi",
                    commit_sha="aaa1111",
                    file_reference="src/calc.py",
                    symbol_reference="compute",
                    question="Nếu x là None thì sao?",
                    expected_answer_points=["TypeError", "Cần validate đầu vào"],
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "main.fetch_commits", return_value=raw_commits
        ), patch(
            "main.CommitAnalyzerAgents.evaluate_commits", return_value=[ev]
        ), patch(
            "main.CommitAnalyzerAgents.generate_defense_questions", return_value=qset
        ):
            json_path, md_path = cli_main.run_pipeline(
                url="https://github.com/org/repo",
                max_commits=5,
                output_dir=tmpdir,
            )
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())
            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["total_commits"], 1)
            self.assertEqual(data["defense_questions"][0]["author"], "alice")


class TestExperimentsRunner(unittest.TestCase):
    """Kiểm thử các hàm tính toán TN-01, TN-02, TN-03 và xuất CHAPTER4_EVIDENCE.md trong run_experiments.py."""

    def test_tn02_metrics_and_tn03_metrics_and_markdown(self) -> None:
        import run_experiments
        from src.scorer import DEFAULT_W_TYPE

        commits = [
            make_cleaned_commit(
                sha=f"sha_{i:03d}",
                author="alice" if i < 6 else "bob",
                additions=10 + i * 20,
                deletions=5,
                valid_files=["src/app.py"],
                filtered_diff=(
                    "=== FILE: src/app.py (modified) ===\n"
                    "@@ -1,2 +1,3 @@\n+def process_data(x):\n+    return x * 2"
                ),
            )
            for i in range(10)
        ]
        # Tạo thêm 1 commit rỗng để test lọc nhiễu
        empty_c = CleanedCommit(
            sha="sha_empty",
            author_raw="bob <b@e.com>",
            author_normalized="bob",
            date="2026-12-05T10:00:00Z",
            message="chore: format",
            parent_count=1,
            total_additions=100,
            total_deletions=100,
            filtered_diff="",
            valid_files=[],
            raw_char_count=5000,
            cleaned_char_count=0,
            is_empty_after_filter=True,
            needs_map_reduce=False,
            skipped_files=["package-lock.json"],
            truncated_patch_files=[],
        )
        all_commits = commits + [empty_c]
        evals_main = [
            CommitEvaluation(
                category="feat",
                reasoning="Logic rõ ràng.",
                scores=CommitScores(technical_complexity=3, architectural_impact=3, code_quality=4),
                key_symbols=["process_data"],
                tool_calls_used=1 if i == 0 else 0,
            )
            for i in range(10)
        ] + [
            CommitEvaluation(
                category="docs_chore",
                reasoning="Chỉ thay đổi file cấu hình/tự sinh/dấu cách, lọc tự động không gọi AI.",
                scores=CommitScores(technical_complexity=1, architectural_impact=1, code_quality=1),
                key_symbols=[],
                tool_calls_used=0,
            )
        ]

        selected_10 = run_experiments.select_tn02_commits(all_commits, evals_main, limit=10)
        self.assertEqual(len(selected_10), 10)
        self.assertNotIn("sha_empty", [c.sha for c in selected_10])

        # Mô phỏng 3 lượt chấm lặp: lượt 1 và 2 khớp 100%, lượt 3 hơi lệch 1 commit
        run1 = evals_main[:10]
        run2 = evals_main[:10]
        run3 = list(evals_main[:10])
        run3[0] = CommitEvaluation(
            category="fix",
            reasoning="Khác phân loại.",
            scores=CommitScores(technical_complexity=4, architectural_impact=3, code_quality=4),
            key_symbols=["process_data"],
        )

        tn02 = run_experiments.compute_tn02_metrics(selected_10, [run1, run2, run3], DEFAULT_W_TYPE)
        self.assertEqual(tn02["num_commits"], 10)
        self.assertEqual(tn02["num_runs"], 3)
        self.assertAlmostEqual(tn02["exact_category_agreement_pct"], 90.0, places=2)
        self.assertGreater(tn02["total_score_sd"], 0.0)
        self.assertGreater(tn02["mae_around_mean"], 0.0)

        scoring_res = score_and_aggregate(all_commits, evals_main)
        top_map = {
            "alice": select_top_commits_for_defense(scoring_res.scored_commits, "alice", top_k=3),
            "bob": select_top_commits_for_defense(scoring_res.scored_commits, "bob", top_k=3),
        }
        qset_alice = DefenseQuestionSet(
            author="alice",
            verification_retries=1,
            defense_questions=[
                DefenseQuestion(
                    question_level="Hieu_Logic",
                    commit_sha="sha_000",
                    file_reference="src/app.py",
                    symbol_reference="process_data",
                    question="Câu 1?",
                    expected_answer_points=["Ý 1", "Ý 2"],
                ),
                DefenseQuestion(
                    question_level="Ly_Do_Thiet_Ke",
                    commit_sha="sha_000",
                    file_reference="src/app.py",
                    symbol_reference="process_data",
                    question="Câu 2?",
                    expected_answer_points=["Ý 1", "Ý 2"],
                ),
                DefenseQuestion(
                    question_level="Tinh_Huong_Loi",
                    commit_sha="sha_000",
                    file_reference="src/app.py",
                    symbol_reference="process_data",
                    question="Câu 3?",
                    expected_answer_points=["Ý 1", "Ý 2"],
                ),
            ],
        )

        tn03 = run_experiments.compute_tn03_metrics(all_commits, evals_main, [qset_alice], top_map)
        self.assertEqual(tn03["total_tool_calls"], 1)
        self.assertEqual(tn03["total_verification_retries"], 1)
        self.assertAlmostEqual(tn03["accurate_reference_pct"], 100.0, places=2)
        self.assertGreater(tn03["noise_reduction_pct"], 50.0)

        md = run_experiments.render_chapter4_evidence(
            repo_url="https://github.com/org/repo",
            owner="org",
            repo="repo",
            branch="main",
            model_used="gemini-2.5-flash",
            scoring_result=scoring_res,
            tn02_metrics=tn02,
            tn03_metrics=tn03,
            defense_sets=[qset_alice],
            top_commits_map=top_map,
        )
        self.assertIn("Bảng 4.3", md)
        self.assertIn("Bảng 4.4", md)
        self.assertIn("Bảng 4.5", md)
        self.assertIn("Hình 4.2", md)


if __name__ == "__main__":
    unittest.main()
