import logging

import pytest
from jet.code.markdown_code_extractor import UNKNOWN, MarkdownCodeExtractor


@pytest.fixture
def extractor() -> MarkdownCodeExtractor:
    return MarkdownCodeExtractor()


def fenced(intro: str, code: str = "x = 1", info: str = "python") -> str:
    """Prose followed by one fenced block."""
    return f"{intro}\n```{info}\n{code}\n```"


def path_of(extractor: MarkdownCodeExtractor, markdown: str) -> str | None:
    blocks = extractor.extract_code_blocks(markdown)
    assert len(blocks) == 1
    return blocks[0]["file_path"]


# --------------------------------------------------------------------------- #
# Generic detection (by extension, not by label)
# --------------------------------------------------------------------------- #
class TestGenericDetection:
    @pytest.mark.parametrize(
        "intro",
        [
            "File Path: `src/app.py`",
            "**File:** src/app.py",
            "### `src/app.py`",
            "# src/app.py",
            "Create `src/app.py`:",
            "Save this as src/app.py.",
            "Here is the updated [app](src/app.py)",
        ],
    )
    def test_finds_path_with_any_wording(self, extractor, intro):
        assert path_of(extractor, fenced(intro)) == "src/app.py"

    def test_path_not_immediately_above(self, extractor):
        md = fenced("`src/app.py`\n\nThis file holds the entry point.\n\nIt is small:")
        assert path_of(extractor, md) == "src/app.py"

    def test_lookback_limit_counts_non_blank_lines(self):
        md = fenced("`a.py`\none\ntwo\nthree")
        assert path_of(MarkdownCodeExtractor(max_lookback=3), md) is None
        assert path_of(MarkdownCodeExtractor(max_lookback=4), md) == "a.py"

    def test_blank_lines_do_not_use_up_the_lookback(self):
        md = fenced("`a.py`\n\none\n\ntwo\n\n")
        assert path_of(MarkdownCodeExtractor(max_lookback=3), md) == "a.py"

    def test_nearest_line_wins(self, extractor):
        assert path_of(extractor, fenced("`old.py`\nUpdate `new.py`:")) == "new.py"

    def test_closest_token_wins_on_same_line(self, extractor):
        assert path_of(extractor, fenced("Rename `old.py` to `new.py`:")) == "new.py"

    def test_windows_separators_are_normalized(self, extractor):
        md = fenced("Save as `src\\utils\\helpers.py`:")
        assert path_of(extractor, md) == "src/utils/helpers.py"

    def test_leading_dot_slash_is_removed(self, extractor):
        assert path_of(extractor, fenced("Create `./src/app.py`:")) == "src/app.py"

    def test_extension_comes_from_the_path(self, extractor):
        block = extractor.extract_code_blocks(fenced("`stubs/app.pyi`"))[0]
        assert block["extension"] == ".pyi"


# --------------------------------------------------------------------------- #
# Language compatibility
# --------------------------------------------------------------------------- #
class TestLanguageCompatibility:
    def test_picks_the_path_that_fits_the_language(self, extractor):
        md = fenced("Edit `config.yaml` and `main.py`:")
        assert path_of(extractor, md) == "main.py"

    def test_skips_nearer_path_of_wrong_language(self, extractor):
        md = fenced("`main.py`\nAlso update `config.yaml`:")
        assert path_of(extractor, md) == "main.py"

    def test_no_path_when_nothing_fits(self, extractor):
        assert path_of(extractor, fenced("Edit `config.yaml`:")) is None

    def test_matching_language_is_accepted(self, extractor):
        md = fenced("Edit `config.yaml`:", code="a: 1", info="yaml")
        assert path_of(extractor, md) == "config.yaml"

    def test_shell_block_ignores_data_files(self, extractor):
        md = fenced(
            "Install from `requirements.txt`:", code="pip install x", info="bash"
        )
        assert path_of(extractor, md) is None

    def test_untagged_block_accepts_any_known_extension(self, extractor):
        block = extractor.extract_code_blocks(
            fenced("`requirements.txt`", code="flask", info="")
        )[0]
        assert block["file_path"] == "requirements.txt"
        assert block["language"] == UNKNOWN


# --------------------------------------------------------------------------- #
# False positives
# --------------------------------------------------------------------------- #
class TestFalsePositives:
    @pytest.mark.parametrize(
        "intro, info",
        [
            ("Install Node.js first:", "javascript"),
            ("See example.com for details, e.g. the docs:", "python"),
            ("Requires Python 3.11 or newer:", "python"),
            ("Run the script:", "python"),
        ],
    )
    def test_prose_is_not_a_path(self, extractor, intro, info):
        assert path_of(extractor, fenced(intro, info=info)) is None


# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #
class TestSafety:
    @pytest.mark.parametrize(
        "unsafe",
        [
            "../../etc/passwd.py",
            "src/../../secret.py",
            "/etc/cron.py",
            "~/hack.py",
            r"C:\Users\me\x.py",
            "https://example.com/app.py",
        ],
    )
    def test_unsafe_paths_are_rejected(self, extractor, unsafe):
        assert path_of(extractor, fenced(f"Save to `{unsafe}`:")) is None

    def test_unsafe_path_does_not_hide_a_safe_one_above(self, extractor):
        md = fenced("`src/ok.py`\nSave to `../../evil.py`:")
        assert path_of(extractor, md) == "src/ok.py"


# --------------------------------------------------------------------------- #
# Stale / reused paths
# --------------------------------------------------------------------------- #
class TestNoStalePaths:
    def test_path_is_not_reused_for_the_next_block(self, extractor):
        md = "`a.py`\n```python\n1\n```\n```python\n2\n```"
        paths = [b["file_path"] for b in extractor.extract_code_blocks(md)]
        assert paths == ["a.py", None]

    def test_path_is_not_carried_over_prose(self, extractor):
        md = "`a.py`\n```python\n1\n```\nSome prose\n```python\n2\n```"
        paths = [b["file_path"] for b in extractor.extract_code_blocks(md)]
        assert paths == ["a.py", None]

    def test_several_files_in_one_answer(self, extractor):
        md = (
            "### 1. `src/a.py`\n```python\nA = 1\n```\n"
            "### 2. `src/b.py`\n```python\nB = 2\n```\n"
            "### 3. `config.yaml`\n```yaml\nk: v\n```"
        )
        blocks = extractor.extract_code_blocks(md)
        assert [b["file_path"] for b in blocks] == [
            "src/a.py",
            "src/b.py",
            "config.yaml",
        ]
        assert [b["extension"] for b in blocks] == [".py", ".py", ".yaml"]


# --------------------------------------------------------------------------- #
# Info string
# --------------------------------------------------------------------------- #
class TestInfoString:
    @pytest.mark.parametrize(
        "info, expected",
        [
            ("python", ("python", None)),
            ("Python", ("python", None)),
            ("py", ("python", None)),
            ("", ("text", None)),
            ('python title="src/app.py"', ("python", "src/app.py")),
            ("python filename=app.py", ("python", "app.py")),
            ("python file='app.py'", ("python", "app.py")),
            ("python:src/app.py", ("python", "src/app.py")),
            (":app.py", ("text", "app.py")),
            ('python title="A dumb example"', ("python", None)),
            ("python title=../x.py", ("python", None)),
        ],
    )
    def test_parse_info_string(self, extractor, info, expected):
        assert extractor.parse_info_string(info) == expected

    def test_info_string_beats_text_above(self, extractor):
        md = fenced("File: `other.py`", info='python title="real.py"')
        assert path_of(extractor, md) == "real.py"

    def test_invalid_info_title_falls_back_to_text(self, extractor):
        md = fenced("`app.py`", info='python title="A dumb example"')
        assert path_of(extractor, md) == "app.py"


# --------------------------------------------------------------------------- #
# Code inside / around fences
# --------------------------------------------------------------------------- #
class TestBlockHandling:
    def test_path_comment_inside_block_stays_code(self, extractor):
        md = "```python\n# File Path: x.py\nprint(1)\n```"
        block = extractor.extract_code_blocks(md)[0]
        assert block["code"] == "# File Path: x.py\nprint(1)"
        assert block["file_path"] is None

    def test_unclosed_block_is_dropped_and_logged(self, extractor, caplog):
        with caplog.at_level(logging.WARNING):
            blocks = extractor.extract_code_blocks("```python\nprint(1)")
        assert blocks == []
        assert "Unclosed code block" in caplog.text

    @pytest.mark.parametrize("body", ["", "\n"])
    def test_empty_block_is_skipped(self, extractor, body):
        assert extractor.extract_code_blocks(f"```python\n{body}```") == []

    def test_detection_is_logged(self, extractor, caplog):
        with caplog.at_level(logging.DEBUG):
            extractor.extract_code_blocks(fenced("`src/app.py`"))
        assert "src/app.py" in caplog.text

    def test_rejects_invalid_lookback(self):
        with pytest.raises(ValueError):
            MarkdownCodeExtractor(max_lookback=0)


# --------------------------------------------------------------------------- #
# get_extension
# --------------------------------------------------------------------------- #
class TestGetExtension:
    @pytest.mark.parametrize(
        "language, path, expected",
        [
            ("python", None, ".py"),
            ("py", "src/a.ts", ".ts"),  # path wins over language
            ("python", "src\\a.pyi", ".pyi"),
            ("python", "src/v1.2/Makefile", ".py"),  # dot in a folder name is ignored
            ("text", None, ".txt"),
            ("brainfuck", None, ""),
        ],
    )
    def test_get_extension(self, extractor, language, path, expected):
        assert extractor.get_extension(language, path) == expected


# --------------------------------------------------------------------------- #
# with_text / remove_code_blocks
# --------------------------------------------------------------------------- #
class TestTextModes:
    MD = "Intro text\n\nFile Path: `a.py`\n```python\nprint(1)\n```\nOutro"

    def test_with_text_interleaves_prose_and_hides_label_line(self, extractor):
        blocks = extractor.extract_code_blocks(self.MD, with_text=True)
        assert blocks == [
            {
                "code": "Intro text",
                "language": "text",
                "file_path": None,
                "extension": ".txt",
            },
            {
                "code": "print(1)",
                "language": "python",
                "file_path": "a.py",
                "extension": ".py",
            },
            {
                "code": "Outro",
                "language": "text",
                "file_path": None,
                "extension": ".txt",
            },
        ]

    def test_remove_hides_label_line(self, extractor):
        assert extractor.remove_code_blocks(self.MD) == "Intro text\n\nOutro"

    def test_remove_can_keep_label_line(self, extractor):
        result = extractor.remove_code_blocks(self.MD, keep_file_paths=True)
        assert result == "Intro text\n\nFile Path: `a.py`\nOutro"

    def test_sentence_mentioning_a_path_is_kept(self, extractor):
        md = fenced("Update the main.py file as follows:")
        assert path_of(extractor, md) == "main.py"
        assert extractor.remove_code_blocks(md) == "Update the main.py file as follows:"

    def test_heading_mentioning_a_path_is_kept(self, extractor):
        md = fenced("### Step 1: Create `a.py`")
        assert path_of(extractor, md) == "a.py"
        assert extractor.remove_code_blocks(md) == "### Step 1: Create `a.py`"


# --------------------------------------------------------------------------- #
# Reading Markdown from a file
# --------------------------------------------------------------------------- #
class TestFileInput:
    MD = "File: `a.py`\n```python\nprint(1)\n```\n"

    @pytest.fixture
    def md_file(self, tmp_path):
        file = tmp_path / "answer.md"
        file.write_text(self.MD, encoding="utf-8")
        return file

    def test_path_object(self, extractor, md_file):
        blocks = extractor.extract_code_blocks(md_file)
        assert [(b["file_path"], b["code"]) for b in blocks] == [("a.py", "print(1)")]

    def test_string_path(self, extractor, md_file):
        blocks = extractor.extract_code_blocks(str(md_file))
        assert [b["file_path"] for b in blocks] == ["a.py"]

    def test_string_path_with_surrounding_spaces(self, extractor, md_file):
        blocks = extractor.extract_code_blocks(f"  {md_file}  ")
        assert [b["file_path"] for b in blocks] == ["a.py"]

    def test_utf8_bom_is_ignored(self, extractor, tmp_path):
        file = tmp_path / "bom.md"
        file.write_bytes(b"\xef\xbb\xbf" + self.MD.encode("utf-8"))
        blocks = extractor.extract_code_blocks(file)
        assert [b["file_path"] for b in blocks] == ["a.py"]

    def test_with_text_works_on_files(self, extractor, md_file):
        blocks = extractor.extract_code_blocks(md_file, with_text=True)
        assert [b["language"] for b in blocks] == ["python"]  # label line is hidden

    def test_remove_code_blocks_from_file(self, extractor, tmp_path):
        file = tmp_path / "doc.markdown"
        file.write_text("Intro\n```python\nx\n```\nOutro", encoding="utf-8")
        assert extractor.remove_code_blocks(file) == "Intro\nOutro"

    @pytest.mark.parametrize("as_str", [False, True])
    def test_missing_file_raises(self, extractor, tmp_path, as_str):
        missing = tmp_path / "nope.md"
        with pytest.raises(FileNotFoundError):
            extractor.extract_code_blocks(str(missing) if as_str else missing)

    def test_directory_is_not_a_file(self, extractor, tmp_path):
        folder = tmp_path / "folder.md"
        folder.mkdir()
        with pytest.raises(FileNotFoundError):
            extractor.extract_code_blocks(folder)

    def test_large_file_is_refused(self, extractor, md_file, monkeypatch):
        monkeypatch.setattr("jet.code.markdown_code_extractor.MAX_FILE_BYTES", 10)
        with pytest.raises(ValueError, match="too large"):
            extractor.extract_code_blocks(md_file)

    @pytest.mark.parametrize("text", ["just some text", "", "```python\nx\n```"])
    def test_plain_markdown_is_not_treated_as_a_path(self, extractor, text):
        # Must not raise FileNotFoundError.
        extractor.extract_code_blocks(text)

    def test_reading_is_logged(self, extractor, md_file, caplog):
        with caplog.at_level(logging.DEBUG):
            extractor.extract_code_blocks(md_file)
        assert "Reading Markdown from" in caplog.text
