"""
Flexible script to extract code blocks from various LLM output formats
and save them to files. Supports multiple markdown patterns, languages,
and heading styles via pluggable parsers.
"""

import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CodeBlock:
    """Represents an extracted code block with metadata."""

    file_path: str
    code_content: str
    language: str = "unknown"
    parser_name: str = ""
    line_number: int = 0

    def __post_init__(self):
        """Ensure code ends with newline."""
        if self.code_content and not self.code_content.endswith("\n"):
            self.code_content += "\n"

    def get_extension(self) -> str:
        """Map language to file extension."""
        lang_to_ext = {
            "python": ".py",
            "javascript": ".js",
            "js": ".js",
            "typescript": ".ts",
            "html": ".html",
            "css": ".css",
            "java": ".java",
            "cpp": ".cpp",
            "c": ".c",
            "rust": ".rs",
            "go": ".go",
            "sql": ".sql",
            "markdown": ".md",
            "json": ".json",
            "yaml": ".yaml",
            "xml": ".xml",
            "bash": ".sh",
            "shell": ".sh",
            "jsx": ".jsx",
            "tsx": ".tsx",
        }
        return lang_to_ext.get(self.language.lower(), f".{self.language}")


class CodeBlockParser(ABC):
    """Abstract base class for code block parsers."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        pass

    def _resolve_path(self, file_path: str, base_dir: Optional[str] = None) -> str:
        if base_dir and not os.path.isabs(file_path):
            return os.path.join(base_dir, file_path)
        return file_path


class CommentPathParser(CodeBlockParser):
    COMMENT_PATTERNS = {
        "python": [r"#\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"],
        "javascript": [
            r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$",
            r"/\*\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*\*/",
        ],
        "js": [
            r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$",
            r"/\*\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*\*/",
        ],
        "typescript": [
            r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$",
            r"/\*\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*\*/",
        ],
        "css": [r"/\*\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*\*/"],
        "html": [r"<!--\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*-->"],
        "java": [
            r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$",
            r"/\*\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*\*/",
        ],
        "cpp": [
            r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$",
            r"/\*\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*\*/",
        ],
        "rust": [r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"],
        "go": [r"//\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"],
        "sql": [r"--\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"],
        "bash": [r"#\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"],
        "shell": [r"#\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"],
    }
    FILE_EXTENSIONS = [
        r"\.py",
        r"\.js",
        r"\.jsx",
        r"\.ts",
        r"\.tsx",
        r"\.html",
        r"\.htm",
        r"\.css",
        r"\.scss",
        r"\.sass",
        r"\.java",
        r"\.cpp",
        r"\.cc",
        r"\.cxx",
        r"\.c",
        r"\.h",
        r"\.rs",
        r"\.go",
        r"\.rb",
        r"\.php",
        r"\.sql",
        r"\.md",
        r"\.json",
        r"\.yaml",
        r"\.yml",
        r"\.xml",
        r"\.sh",
        r"\.bash",
        r"\.zsh",
        r"\.ps1",
        r"\.swift",
        r"\.kt",
        r"\.scala",
    ]
    # Fallback path scan only looks at the first few non-blank lines of a
    # code block, so prose mentions deeper in the block are never harvested.
    FALLBACK_MAX_LINES = 3

    @property
    def name(self) -> str:
        return "comment_path"

    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        pattern = r"```(\w+)\s*\n(.*?)```"
        matches = re.finditer(pattern, text, re.DOTALL)
        blocks = []
        ext_pattern_str = "|".join(self.FILE_EXTENSIONS)
        path_regex = re.compile(
            rf"[`*_]*(?P<path>[A-Za-z0-9_./\\-]+?(?:{ext_pattern_str}))"
            rf"(?![A-Za-z0-9_-])[`*_]*",
            re.IGNORECASE,
        )
        for match in matches:
            language = match.group(1).lower()
            content = match.group(2)
            comment_patterns = self.COMMENT_PATTERNS.get(
                language, [r"#\s*(?:file[:\s]+)?(/?[A-Za-z0-9_./\\-]+\.\w+)\s*$"]
            )
            file_path_comment = None
            lines = content.split("\n")
            for line in lines:
                for comment_pattern in comment_patterns:
                    path_match = re.search(comment_pattern, line)
                    if path_match:
                        extracted_path = (
                            path_match.group(1)
                            if path_match.lastindex
                            else path_match.group(0)
                        )
                        cleaned_path = extracted_path.strip().lstrip("/")
                        file_path_comment = cleaned_path
                        break
                if file_path_comment:
                    break
            if not file_path_comment:
                # Only inspect the leading non-blank lines of the block.
                inspected = 0
                for line in lines:
                    if not line.strip():
                        continue
                    inspected += 1
                    if inspected > self.FALLBACK_MAX_LINES:
                        break
                    path_match = path_regex.search(line)
                    if path_match:
                        file_path_comment = path_match.group("path")
                        logger.debug(
                            f"Fallback path extracted from line: "
                            f"{line.strip()!r} -> {file_path_comment!r}"
                        )
                        break
            if file_path_comment:
                resolved_path = self._resolve_path(file_path_comment, base_dir)
                code_content = content.strip()
                logger.debug(f"CommentPathParser found: {resolved_path}")
                blocks.append(
                    CodeBlock(
                        file_path=resolved_path,
                        code_content=code_content,
                        language=language,
                        parser_name=self.name,
                    )
                )
        return blocks


class FlexibleHeadingPathParser(CodeBlockParser):
    FILE_EXTENSIONS = [
        r"\.py",
        r"\.js",
        r"\.jsx",
        r"\.ts",
        r"\.tsx",
        r"\.html",
        r"\.htm",
        r"\.css",
        r"\.scss",
        r"\.sass",
        r"\.java",
        r"\.cpp",
        r"\.cc",
        r"\.cxx",
        r"\.c",
        r"\.h",
        r"\.rs",
        r"\.go",
        r"\.rb",
        r"\.php",
        r"\.sql",
        r"\.md",
        r"\.json",
        r"\.yaml",
        r"\.yml",
        r"\.xml",
        r"\.sh",
        r"\.bash",
        r"\.zsh",
        r"\.ps1",
        r"\.swift",
        r"\.kt",
        r"\.scala",
        r"\.r",
        r"\.R",
    ]

    # How far back above a fence we are willing to look for an owning heading.
    # Bounds the walk so pathological inputs cannot scan the whole document.
    MAX_HEADER_LOOKBACK_LINES = 10

    @property
    def name(self) -> str:
        return "flexible_heading"

    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        blocks = []
        code_block_pattern = r"```(\w*)\s*\n(.*?)```"
        code_matches = list(re.finditer(code_block_pattern, text, re.DOTALL))
        if not code_matches:
            logger.debug("No code blocks found for heading parsing.")
            return []

        ext_pattern_str = "|".join(self.FILE_EXTENSIONS)
        heading_line_re = re.compile(r"^#{1,6}\s+(.+?)\s*$")
        top_heading_re = re.compile(r"^#{1,2}\s+(.+?)\s*$")
        hr_re = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})\s*$")
        fence_re = re.compile(r"^\s*```")
        filename_token_re = re.compile(
            rf"[`*_]*(?P<path>[A-Za-z0-9_./\\-]+?(?:{ext_pattern_str}))"
            rf"(?![A-Za-z0-9_-])[`*_]*",
            re.IGNORECASE,
        )

        for code_match in code_matches:
            code_start_pos = code_match.start()
            language = code_match.group(1).lower() if code_match.group(1) else "unknown"
            code_content = code_match.group(2).strip()
            preceding_lines = text[:code_start_pos].splitlines()
            found_filename = None

            lookback = 0
            for line_content in reversed(preceding_lines):
                lookback += 1
                if lookback > self.MAX_HEADER_LOOKBACK_LINES:
                    break

                stripped = line_content.strip()
                if not stripped:
                    continue

                # A previous code fence: we've left the header zone.
                if fence_re.match(line_content):
                    break

                # A horizontal rule: section boundary.
                if hr_re.match(stripped):
                    break

                hm = heading_line_re.match(stripped)
                if hm:
                    fm = filename_token_re.search(hm.group(1))
                    if fm:
                        found_filename = fm.group("path")
                        logger.debug(
                            f"Found heading '{stripped}' -> '{found_filename}'"
                        )
                        break
                    # Heading with no filename token. If it is an h1/h2
                    # section divider, we've left the header zone for this
                    # block. Otherwise it is a filename-free sub-heading and
                    # we keep walking up to see if a filename heading sits
                    # above it.
                    if top_heading_re.match(stripped):
                        break
                    continue

                # Prose line. If it mentions a filename, treat that as the
                # boundary — a filename inside prose above the fence is the
                # leak we are closing. Otherwise it is description and we
                # keep walking up to the owning heading.
                if filename_token_re.search(stripped):
                    break
                continue

            if found_filename:
                resolved_path = self._resolve_path(found_filename, base_dir)
                blocks.append(
                    CodeBlock(
                        file_path=resolved_path,
                        code_content=code_content,
                        language=language,
                        parser_name=self.name,
                    )
                )
            else:
                logger.debug(
                    f"No valid heading found for code block at pos {code_start_pos}"
                )

        return blocks

    def _clean_filename(self, raw: str) -> str:
        """Legacy helper; parse() now extracts the filename token directly."""
        cleaned = raw.strip()
        cleaned = re.sub(r"^[*_`]+", "", cleaned)
        cleaned = re.sub(r"[*_`]+$", "", cleaned)
        cleaned = cleaned.strip()
        ext_pattern_str = "|".join(self.FILE_EXTENSIONS)
        if not re.search(
            rf"(?:{ext_pattern_str})(?![A-Za-z0-9_-])", cleaned, re.IGNORECASE
        ):
            return ""
        return cleaned


class HybridPathParser(CodeBlockParser):
    @property
    def name(self) -> str:
        return "hybrid"

    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        pattern = r"(?:###\s+\*\*(.+?\.py)\*\*\s*\n(?:[^\n]*\n)*?)?```python\s*\n(?:(#\s*(/.+?)\s*\n))?(.*?)```"
        matches = re.finditer(pattern, text, re.DOTALL)
        blocks = []
        for match in matches:
            heading_filename = match.group(1)
            comment_path = match.group(3)
            code_content = match.group(4).strip()
            if comment_path:
                file_path = self._resolve_path(comment_path.strip(), base_dir)
            elif heading_filename:
                file_path = self._resolve_path(heading_filename.strip(), base_dir)
            else:
                continue
            blocks.append(
                CodeBlock(
                    file_path=file_path,
                    code_content=code_content,
                    language="python",
                    parser_name=self.name,
                )
            )
        return blocks


class ExtractorEngine:
    def __init__(
        self,
        base_dir: Optional[str] = None,
        languages: Optional[list[str]] = None,
        exclude_languages: Optional[list[str]] = None,
        dry_run: bool = False,
    ):
        self.base_dir = base_dir
        self.languages = [lang.lower() for lang in languages] if languages else None
        self.exclude_languages = (
            [lang.lower() for lang in exclude_languages] if exclude_languages else None
        )
        self.dry_run = dry_run
        self.parsers: list[CodeBlockParser] = []
        self.created_files: list[str] = []

    def register_parser(self, parser: CodeBlockParser) -> None:
        self.parsers.append(parser)

    def get_blocks(self, text: str) -> list[CodeBlock]:
        """Extract blocks without saving to disk. Useful for testing."""
        if not text.strip():
            return []
        all_blocks: list[CodeBlock] = []
        for parser in self.parsers:
            try:
                blocks = parser.parse(text, self.base_dir)
                logger.info(f"Parser '{parser.name}' found {len(blocks)} block(s)")
                all_blocks.extend(blocks)
            except Exception as e:
                logger.warning(f"Parser '{parser.name}' failed: {e}")
        seen_paths = set()
        unique_blocks = []
        for block in all_blocks:
            if block.file_path not in seen_paths:
                seen_paths.add(block.file_path)
                unique_blocks.append(block)
        if self.languages:
            unique_blocks = [b for b in unique_blocks if b.language in self.languages]
        if self.exclude_languages:
            unique_blocks = [
                b for b in unique_blocks if b.language not in self.exclude_languages
            ]
        return unique_blocks

    def extract(self, text: str) -> list[str]:
        blocks = self.get_blocks(text)
        self.created_files = []
        for block in blocks:
            try:
                self._save_block(block)
            except Exception as e:
                logger.error(f"Error saving {block.file_path}: {e}")
        return self.created_files

    def _save_block(self, block: CodeBlock) -> None:
        if self.dry_run:
            logger.info(f"[DRY RUN] Would create: {block.file_path}")
            self.created_files.append(block.file_path)
            return
        file_dir = os.path.dirname(block.file_path)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)
        with open(block.file_path, "w", encoding="utf-8") as f:
            f.write(block.code_content)
        self.created_files.append(block.file_path)
        logger.info(f"Created: {block.file_path}")


def create_default_engine(
    base_dir: Optional[str] = None,
    dry_run: bool = False,
    languages: Optional[list[str]] = None,
    exclude_languages: Optional[list[str]] = None,
) -> ExtractorEngine:
    engine = ExtractorEngine(
        base_dir=base_dir,
        languages=languages,
        exclude_languages=exclude_languages,
        dry_run=dry_run,
    )
    engine.register_parser(FlexibleHeadingPathParser())
    engine.register_parser(HybridPathParser())
    engine.register_parser(CommentPathParser())
    return engine


def main():
    """Main function to process input."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Extract code blocks from LLM output and save to files."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Input file containing LLM response (reads from stdin if not provided)",
    )
    parser.add_argument(
        "--base-dir", "-d", default=None, help="Base directory for relative file paths"
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Output directory (alias for --base-dir)",
    )
    parser.add_argument(
        "--languages",
        "-l",
        nargs="+",
        default=None,
        help="Filter by specific languages (e.g., python javascript css)",
    )
    parser.add_argument(
        "--exclude-languages",
        "-L",
        nargs="+",
        default=None,
        help="Exclude specific languages (e.g., markdown html)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logging to trace parser path extraction",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what files would be created without actually writing them",
    )
    args = parser.parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    base_dir = args.output_dir or args.base_dir
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        if not args.dry_run:
            print(
                "Paste your LLM response (press Ctrl+D on Unix/Mac or Ctrl+Z on Windows when done):"
            )
        text = sys.stdin.read()
    engine = create_default_engine(
        base_dir=base_dir,
        dry_run=args.dry_run,
        languages=args.languages,
        exclude_languages=args.exclude_languages,
    )
    created_files = engine.extract(text)
    prefix = "[DRY RUN] " if args.dry_run else ""
    print(f"\n{'=' * 60}")
    print(f"{prefix}Successfully processed {len(created_files)} file(s)")
    print(f"{'=' * 60}")
    for file_path in created_files:
        status = "Would create" if args.dry_run else "Created"
        print(f"  ✓ {status}: {file_path}")


if __name__ == "__main__":
    main()
