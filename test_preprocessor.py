"""Kiểm thử đơn vị cho Tầng 2 (src/preprocessor.py): Bộ lọc nhiễu 3 lớp và phân luồng 3 nhánh."""

import unittest

from src.models import FileChange, RawCommit
from src.preprocessor import (
    filter_whitespace_only_diff,
    get_commit_route,
    is_blacklisted_file,
    is_generated_file,
    parse_filtered_diff_files,
    preprocess_commit,
    split_diff_into_chunks,
)


def make_raw_commit(files: list[FileChange], sha: str = "abc1234") -> RawCommit:
    """Tạo đối tượng RawCommit mẫu phục vụ kiểm thử."""
    return RawCommit(
        sha=sha,
        author_raw="Dev User <dev@example.com>",
        author_normalized="devuser",
        date="2026-12-05T10:00:00Z",
        message="test: sample commit",
        parent_count=1,
        total_additions=sum(f.additions for f in files),
        total_deletions=sum(f.deletions for f in files),
        files=files,
    )


class TestLayer1Blacklist(unittest.TestCase):
    """Kiểm thử Lớp 1: Loại bỏ các file rác theo config.yaml."""

    def test_blacklisted_lock_build_ide_and_media_files(self) -> None:
        raw_commit = make_raw_commit(
            [
                FileChange(filename="package-lock.json", status="modified", patch="+lock"),
                FileChange(filename="frontend/yarn.lock", status="modified", patch="+yarn"),
                FileChange(filename="mobile/pubspec.lock", status="modified", patch="+pub"),
                FileChange(filename="backend/poetry.lock", status="modified", patch="+poetry"),
                FileChange(filename="build/app.js", status="added", patch="+compiled"),
                FileChange(filename="web/dist/bundle.js", status="added", patch="+dist"),
                FileChange(filename=".dart_tool/package_config.json", status="modified", patch="+dt"),
                FileChange(filename="node_modules/pkg/index.js", status="added", patch="+nm"),
                FileChange(filename=".vscode/settings.json", status="modified", patch="+vs"),
                FileChange(filename="assets/logo.png", status="added", patch=None),
                FileChange(filename="assets/photo.JPG", status="added", patch=None),
                FileChange(filename="assets/icon.svg", status="added", patch="+<svg/>"),
                FileChange(filename="docs/spec.pdf", status="added", patch=None),
                # File mã nguồn hợp lệ không được bị chặn nhầm
                FileChange(
                    filename="src/builder.py",
                    status="modified",
                    patch="@@ -1,2 +1,2 @@\n-x = 1\n+x = 2",
                ),
            ]
        )

        cleaned = preprocess_commit(raw_commit)
        self.assertEqual(cleaned.valid_files, ["src/builder.py"])
        self.assertEqual(len(cleaned.skipped_files), 13)
        self.assertIn("package-lock.json", cleaned.skipped_files)
        self.assertIn("mobile/pubspec.lock", cleaned.skipped_files)
        self.assertIn(".dart_tool/package_config.json", cleaned.skipped_files)
        self.assertIn(".vscode/settings.json", cleaned.skipped_files)
        self.assertIn("assets/photo.JPG", cleaned.skipped_files)
        self.assertFalse(is_blacklisted_file("src/builder.py", ["build/*", "*/build/*"]))


class TestLayer2GeneratedCode(unittest.TestCase):
    """Kiểm thử Lớp 2: Loại bỏ file code tự sinh."""

    def test_generated_extensions_and_headers(self) -> None:
        raw_commit = make_raw_commit(
            [
                FileChange(filename="lib/models/user.g.dart", status="modified", patch="+class _$User {}"),
                FileChange(filename="lib/state/auth.freezed.dart", status="modified", patch="+mixin _$Auth {}"),
                FileChange(filename="api/proto/order.pb.go", status="modified", patch="+type Order struct {}"),
                FileChange(
                    filename="src/api_client.ts",
                    status="modified",
                    patch="@@ -1,2 +1,2 @@\n+// GENERATED CODE - DO NOT MODIFY BY HAND\n+export const v = 2;",
                ),
                FileChange(
                    filename="src/schema_map.py",
                    status="modified",
                    patch="@@ -1,2 +1,2 @@\n+# AUTO-GENERATED file\n+SCHEMA_VER = 3",
                ),
                FileChange(
                    filename="src/service.py",
                    status="modified",
                    patch="@@ -1,2 +1,2 @@\n-def get_user(): pass\n+def get_user(): return {}",
                ),
            ]
        )

        cleaned = preprocess_commit(raw_commit)
        self.assertEqual(cleaned.valid_files, ["src/service.py"])
        self.assertEqual(
            set(cleaned.skipped_files),
            {
                "lib/models/user.g.dart",
                "lib/state/auth.freezed.dart",
                "api/proto/order.pb.go",
                "src/api_client.ts",
                "src/schema_map.py",
            },
        )
        self.assertTrue(is_generated_file("foo.g.dart"))
        self.assertTrue(is_generated_file("foo.freezed.dart"))
        self.assertTrue(is_generated_file("foo.pb.go"))
        self.assertFalse(is_generated_file("src/service.py", "+print('hello')"))


class TestLayer3WhitespaceFilter(unittest.TestCase):
    """Kiểm thử Lớp 3: Loại bỏ các dòng chỉ đổi khoảng trắng/tab bằng Regex."""

    def test_whitespace_only_diff_removed_completely(self) -> None:
        patch = (
            "@@ -1,5 +1,5 @@\n"
            " def calc(a, b):\n"
            "-    total=a+b\n"
            "-\treturn total\n"
            "+    total = a + b\n"
            "+    return total"
        )
        self.assertEqual(filter_whitespace_only_diff(patch), "")

    def test_mixed_whitespace_and_real_logic_change(self) -> None:
        patch = (
            "@@ -1,3 +1,3 @@\n"
            "-  x=10\n"
            "+    x = 10\n"
            "@@ -10,4 +10,4 @@\n"
            "-  rate = 0.1\n"
            "-  price = base * (1 + rate)\n"
            "+    rate = 0.2\n"
            "+    price = base * (1 + rate)"
        )
        cleaned = filter_whitespace_only_diff(patch)
        self.assertNotIn("@@ -1,3 +1,3 @@", cleaned)
        self.assertIn("@@ -10,4 +10,4 @@", cleaned)
        self.assertIn("-  rate = 0.1", cleaned)
        self.assertIn("+    rate = 0.2", cleaned)
        self.assertNotIn("price = base", cleaned)


class TestThreeBranchRoutingAndChunking(unittest.TestCase):
    """Kiểm thử thống kê và phân luồng 3 nhánh (Rỗng, Vừa phải, Quá dài + Map-Reduce)."""

    def test_branch_1_empty_after_filter(self) -> None:
        raw_commit = make_raw_commit(
            [
                FileChange(filename="package-lock.json", status="modified", patch="+" + ("a" * 500)),
                FileChange(filename="lib/user.g.dart", status="modified", patch="+" + ("b" * 200)),
                FileChange(
                    filename="src/format_only.py",
                    status="modified",
                    patch="@@ -1,2 +1,2 @@\n-  a=1\n+    a = 1",
                ),
            ]
        )

        cleaned = preprocess_commit(raw_commit)
        expected_raw = sum(len(f.patch or "") for f in raw_commit.files)
        self.assertEqual(cleaned.raw_char_count, expected_raw)
        self.assertEqual(cleaned.cleaned_char_count, 0)
        self.assertEqual(cleaned.valid_files, [])
        self.assertEqual(len(cleaned.skipped_files), 3)
        self.assertTrue(cleaned.is_empty_after_filter)
        self.assertFalse(cleaned.needs_map_reduce)
        self.assertEqual(get_commit_route(cleaned), "empty")

    def test_branch_2_direct_scoring(self) -> None:
        raw_commit = make_raw_commit(
            [
                FileChange(
                    filename="src/auth.py",
                    status="modified",
                    patch="@@ -1,2 +1,3 @@\n def login(u):\n-    return False\n+    return verify(u)",
                ),
                FileChange(filename="yarn.lock", status="modified", patch="+dep@1.0.0"),
            ]
        )

        cleaned = preprocess_commit(raw_commit)
        self.assertFalse(cleaned.is_empty_after_filter)
        self.assertFalse(cleaned.needs_map_reduce)
        self.assertEqual(cleaned.valid_files, ["src/auth.py"])
        self.assertEqual(cleaned.skipped_files, ["yarn.lock"])
        self.assertGreater(cleaned.raw_char_count, cleaned.cleaned_char_count - 40)
        self.assertEqual(cleaned.cleaned_char_count, len(cleaned.filtered_diff))
        self.assertEqual(get_commit_route(cleaned), "direct")

    def test_branch_3_map_reduce_by_chars_and_split_chunks(self) -> None:
        large_patch_1 = "@@ -1,1 +1,1 @@\n+" + ("x" * 6000)
        large_patch_2 = "@@ -1,1 +1,1 @@\n+" + ("y" * 6000)
        large_patch_3 = "@@ -1,1 +1,1 @@\n+" + ("z" * 5000)
        files = [
            FileChange(filename="src/mod1.py", status="modified", patch=large_patch_1),
            FileChange(filename="src/mod2.py", status="modified", patch=large_patch_2),
            FileChange(filename="src/mod3.py", status="modified", patch=large_patch_3),
        ]
        raw_commit = make_raw_commit(files)

        cleaned = preprocess_commit(raw_commit)
        self.assertFalse(cleaned.is_empty_after_filter)
        self.assertTrue(cleaned.needs_map_reduce)
        self.assertGreater(cleaned.cleaned_char_count, 15000)
        self.assertEqual(get_commit_route(cleaned), "map_reduce")

        parsed_files = parse_filtered_diff_files(cleaned.filtered_diff)
        chunks = split_diff_into_chunks(parsed_files, max_chars=8000)
        self.assertEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 8000)

    def test_branch_3_map_reduce_by_file_count_over_10(self) -> None:
        files = [
            FileChange(
                filename=f"src/file_{idx}.py",
                status="modified",
                patch=f"@@ -1,1 +1,1 @@\n+val = {idx}",
            )
            for idx in range(11)
        ]
        raw_commit = make_raw_commit(files)

        cleaned = preprocess_commit(raw_commit)
        self.assertEqual(len(cleaned.valid_files), 11)
        self.assertLess(cleaned.cleaned_char_count, 15000)
        self.assertTrue(cleaned.needs_map_reduce)
        self.assertEqual(get_commit_route(cleaned), "map_reduce")

        chunks = split_diff_into_chunks(files, max_chars=8000)
        self.assertEqual(len(chunks), 1)
        self.assertIn("src/file_10.py", chunks[0])

    def test_split_oversized_single_file_and_truncated_patch_tracking(self) -> None:
        huge_lines = "\n".join(f"+line_{i} = {i}" for i in range(600))
        oversized_file = FileChange(filename="src/huge.py", status="added", patch=huge_lines)
        chunks = split_diff_into_chunks([oversized_file], max_chars=8000)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 8000)
            self.assertIn("src/huge.py", chunk)

        raw_with_none = make_raw_commit(
            [FileChange(filename="src/giant_binary_or_truncated.py", status="modified", patch=None)]
        )
        cleaned = preprocess_commit(raw_with_none)
        self.assertTrue(cleaned.is_empty_after_filter)
        self.assertEqual(cleaned.truncated_patch_files, ["src/giant_binary_or_truncated.py"])
        self.assertEqual(cleaned.skipped_files, ["src/giant_binary_or_truncated.py"])


if __name__ == "__main__":
    unittest.main()
