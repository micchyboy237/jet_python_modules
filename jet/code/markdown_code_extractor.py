"""Extract fenced code blocks, and the file each one belongs to, from Markdown."""

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import NamedTuple, TypedDict

logger = logging.getLogger(__name__)

CODE_BLOCK_PATTERN = r"```[ \t]*(\w+)?[ \t]*\n(.*?)\n```"
UNKNOWN = "text"

# How many non-blank lines above a code block are searched for a file path.
DEFAULT_MAX_LOOKBACK = 6
MAX_PATH_LENGTH = 255

# Reading Markdown from disk: a one-line string ending in one of these suffixes
# is treated as a file path; anything else is treated as Markdown text.
MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".txt"})
MAX_SOURCE_PATH_LENGTH = 4096
MAX_FILE_BYTES = 5 * 1024 * 1024  # refuse to read files larger than 5 MB

# A "word" that can be part of a path. Whitespace, backticks, quotes, '*', ':'
# and brackets all split a line into separate tokens.
PATH_TOKEN_PATTERN = re.compile(r"[\w.\-+@/\\]+")

# title="src/app.py", filename=app.py, file='app.py', name=app.py
INFO_ATTR_PATTERN = re.compile(
    r"""\b(?:title|filename|file|name)\s*=\s*(?:"([^"]*)"|'([^']*)'|(\S+))""",
    re.IGNORECASE,
)

# Words allowed on a line that only *labels* a path. Only used to decide whether
# the line can be hidden from the prose, never to detect the path itself.
LABEL_WORDS = frozenset({"file", "path", "filepath", "filename", "name", "location"})

# Look like file names but are really product names.
NON_FILE_NAMES = frozenset(
    {
        "node.js",
        "next.js",
        "nuxt.js",
        "nest.js",
        "vue.js",
        "react.js",
        "express.js",
        "three.js",
        "chart.js",
        "d3.js",
    }
)


class CodeBlock(TypedDict):
    """Represents a code block with associated metadata."""

    code: str  # The code content.
    language: str  # Programming language of the code block.
    file_path: str | None  # The file path associated with the code block.
    # The file extension inferred from the language or file path.
    extension: str | None


class _PathMatch(NamedTuple):
    line_index: int  # Index of the line (in the text above the block).
    path: str  # Cleaned, safe, relative path.
    raw: str  # The token as it was written in the line.


@dataclass
class _Part:
    """One piece of the document: a run of prose lines or one code block."""

    is_code: bool
    lines: list[str] = field(default_factory=list)
    language: str = UNKNOWN
    file_path: str | None = None
    # Prose parts only: index of a pure "label" line to hide (see LABEL_WORDS).
    drop_line: int | None = None


class MarkdownCodeExtractor:
    """Extracts code blocks from Markdown content."""

    LANGUAGE_ALIASES = {
        "py": "python",
        "js": "javascript",
        "ts": "typescript",
        "jsx": "javascript",  # or "jsx"
        "rb": "ruby",
        "yml": "yaml",
        "yaml": "yaml",
        "md": "markdown",
        "txt": "text",
        "text": "text",
        "sh": "bash",
        "bash": "bash",
        "zsh": "bash",
        "shell": "bash",
        "json": "json",
        "html": "html",
        "css": "css",
        # add more as needed
    }

    # Default extension per language (used when no file path is known).
    LANGUAGE_EXTENSIONS = {
        "python": ".py",
        "javascript": ".js",
        "typescript": ".ts",
        "ruby": ".rb",
        "yaml": ".yaml",  # or .yml—choose one
        "text": ".txt",
        "markdown": ".md",
        "bash": ".sh",
        "json": ".json",
        "html": ".html",
        "css": ".css",
        "java": ".java",
        "cpp": ".cpp",
        "c": ".c",
        "go": ".go",
        "php": ".php",
        "cypher": ".cypher",
        "rust": ".rs",
        "sql": ".sql",
        "toml": ".toml",
        "xml": ".xml",
        "unknown": "",
    }

    # Every extension a language may legitimately use. A path found in the text
    # is only accepted for a block when its extension is listed here.
    # Languages missing from this table (e.g. "text") accept any known extension.
    LANGUAGE_FILE_EXTENSIONS = {
        "python": {".py", ".pyi"},
        "javascript": {".js", ".jsx", ".mjs", ".cjs"},
        "typescript": {".ts", ".tsx"},
        "ruby": {".rb"},
        "yaml": {".yaml", ".yml"},
        "markdown": {".md", ".markdown"},
        "bash": {".sh", ".bash", ".zsh"},
        "json": {".json", ".jsonc"},
        "html": {".html", ".htm"},
        "css": {".css", ".scss"},
        "java": {".java"},
        "cpp": {".cpp", ".cc", ".cxx", ".hpp", ".h"},
        "c": {".c", ".h"},
        "go": {".go"},
        "php": {".php"},
        "cypher": {".cypher", ".cql"},
        "rust": {".rs"},
        "sql": {".sql"},
        "toml": {".toml"},
        "xml": {".xml"},
    }

    # Only tokens ending in one of these are ever treated as file paths.
    KNOWN_EXTENSIONS = frozenset(
        ext for exts in LANGUAGE_FILE_EXTENSIONS.values() for ext in exts
    ) | frozenset({".txt", ".cfg", ".ini", ".csv"})

    def __init__(self, max_lookback: int = DEFAULT_MAX_LOOKBACK) -> None:
        if max_lookback < 1:
            raise ValueError("max_lookback must be at least 1")
        self.max_lookback = max_lookback

    # ------------------------------------------------------------------ #
    # Language / extension helpers
    # ------------------------------------------------------------------ #
    def normalize_language(self, lang: str) -> str:
        """Convert short alias or any case variation → canonical lowercase name"""
        if not lang:
            return "text"  # or "unknown"
        lang = lang.strip().lower()
        return self.LANGUAGE_ALIASES.get(lang, lang)

    def get_extension(self, language: str, file_path: str | None = None) -> str:
        """Determine file extension from the file path first, then the language."""
        if file_path:
            suffix = PurePosixPath(file_path.strip().replace("\\", "/")).suffix.lower()
            if suffix:
                return suffix
            logger.debug("No suffix in path %r, falling back to language", file_path)
        return self.LANGUAGE_EXTENSIONS.get(self.normalize_language(language), "")

    # ------------------------------------------------------------------ #
    # Path detection
    # ------------------------------------------------------------------ #
    def _clean_path(self, raw: str) -> str | None:
        """Return a safe, normalized, relative path, or None if `raw` is not one."""
        candidate = raw.strip().rstrip(".,;:!?").replace("\\", "/")
        if (
            not candidate
            or len(candidate) > MAX_PATH_LENGTH
            or candidate.startswith(("/", "~"))  # absolute / home paths
            or ":" in candidate  # URLs, Windows drives
            or any(ch.isspace() or ord(ch) < 32 for ch in candidate)
        ):
            return None

        path = PurePosixPath(candidate)  # also collapses "./" and "//"
        if ".." in path.parts or path.name.lower() in NON_FILE_NAMES:
            return None
        if path.suffix.lower() not in self.KNOWN_EXTENSIONS:
            return None
        return str(path)

    def parse_info_string(self, info: str) -> tuple[str, str | None]:
        """Split a fence info string into (language, file_path).

        Supported forms: ``python``, ``python title="a.py"``, ``python filename=a.py``
        and ``python:src/a.py``. Anything that is not a safe path is ignored.
        """
        info = info.strip()
        candidates: list[str] = []

        if match := INFO_ATTR_PATTERN.search(info):
            candidates.append(match.group(1) or match.group(2) or match.group(3) or "")
            info = f"{info[: match.start()]} {info[match.end() :]}"

        words = info.split()
        token, _, colon_path = (words[0] if words else "").partition(":")
        candidates.append(colon_path)

        file_path = None
        for candidate in candidates:
            file_path = self._clean_path(candidate)
            if file_path:
                break

        language = self.normalize_language(token)
        logger.debug("Fence info %r -> lang=%r path=%r", info, language, file_path)
        return language, file_path

    def _find_file_path(self, lines: list[str], language: str) -> _PathMatch | None:
        """Search the prose above a block for the closest path that fits `language`.

        Walks upward (nearest line first, last token first) through at most
        `max_lookback` non-blank lines and returns the first token that is a
        safe path whose extension belongs to the block's language.
        """
        allowed = self.LANGUAGE_FILE_EXTENSIONS.get(language)  # None = any known
        checked = 0

        for index in range(len(lines) - 1, -1, -1):
            line = lines[index]
            if not line.strip():
                continue
            if checked >= self.max_lookback:
                break
            checked += 1

            for raw in reversed(PATH_TOKEN_PATTERN.findall(line)):
                path = self._clean_path(raw)
                if not path:
                    continue
                if (
                    allowed is not None
                    and PurePosixPath(path).suffix.lower() not in allowed
                ):
                    logger.debug("Skip %r: extension does not fit %r", path, language)
                    continue
                return _PathMatch(index, path, raw)
        return None

    @staticmethod
    def _is_label_only(line: str, raw: str) -> bool:
        """True if the line holds nothing but the path and a label such as 'File:'."""
        remainder = line.replace(raw, " ", 1)
        words = {word.lower() for word in re.findall(r"[^\W\d_]+", remainder)}
        return words <= LABEL_WORDS

    # ------------------------------------------------------------------ #
    # Input loading / parsing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _looks_like_path(source: str) -> bool:
        """True for a one-line string that ends in a Markdown suffix."""
        text = source.strip()
        return (
            bool(text)
            and "\n" not in text
            and len(text) <= MAX_SOURCE_PATH_LENGTH
            and Path(text).suffix.lower() in MARKDOWN_SUFFIXES
        )

    def _read_source(self, source: str | os.PathLike[str]) -> str:
        """Return Markdown text from raw Markdown or from a Markdown file path.

        - A `Path` / `os.PathLike` is always a file.
        - A `str` is a file only if it looks like a path (see `_looks_like_path`).
        - A path that does not point to a regular file raises FileNotFoundError.
        """
        if isinstance(source, str):
            if not self._looks_like_path(source):
                return source
            path = Path(source.strip())
        else:
            path = Path(source)

        path = path.expanduser()
        if not path.is_file():
            logger.error("Markdown file not found: %s", path)
            raise FileNotFoundError(f"Markdown file not found: {path}")

        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            logger.error("Markdown file too large: %s (%d bytes)", path, size)
            raise ValueError(
                f"Markdown file too large ({size} bytes, limit {MAX_FILE_BYTES}): {path}"
            )

        logger.debug("Reading Markdown from %s (%d bytes)", path, size)
        return path.read_text(encoding="utf-8-sig")  # also strips a BOM

    def _parse(self, markdown: str) -> list[_Part]:
        """Split Markdown into alternating prose / code parts and resolve paths."""
        parts: list[_Part] = []
        text: list[str] = []
        code: list[str] = []
        inside_code = False
        language, info_path = UNKNOWN, None

        for line in markdown.strip().splitlines():
            if line.startswith("```"):
                if inside_code:
                    parts.append(_Part(True, code, language, info_path))
                    inside_code = False
                else:
                    parts.append(_Part(False, text))
                    text, code = [], []
                    language, info_path = self.parse_info_string(line.lstrip("`"))
                    inside_code = True
                continue
            (code if inside_code else text).append(line)

        if inside_code:
            logger.warning("Unclosed code block dropped (%d lines)", len(code))
        else:
            parts.append(_Part(False, text))

        self._resolve_file_paths(parts)
        return parts

    def _resolve_file_paths(self, parts: list[_Part]) -> None:
        """Give each code block a path: info string first, then the prose above it.

        Prose only reaches back to the previous code block, so a path is never
        reused or carried over to a later block.
        """
        for index, part in enumerate(parts):
            if not part.is_code:
                continue
            if part.file_path:
                logger.debug(
                    "Block %d: path %r from info string", index, part.file_path
                )
                continue

            previous = parts[index - 1]  # parts always alternate prose / code
            match = self._find_file_path(previous.lines, part.language)
            if not match:
                logger.debug("Block %d (%s): no file path found", index, part.language)
                continue

            part.file_path = match.path
            logger.debug(
                "Block %d (%s): path %r found on text line %d",
                index,
                part.language,
                match.path,
                match.line_index,
            )
            if self._is_label_only(previous.lines[match.line_index], match.raw):
                previous.drop_line = match.line_index

    @staticmethod
    def _visible_lines(part: _Part, keep_path_line: bool = False) -> list[str]:
        return [
            line
            for i, line in enumerate(part.lines)
            if keep_path_line or i != part.drop_line
        ]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def extract_code_blocks(
        self, markdown: str | os.PathLike[str], with_text: bool = False
    ) -> list[CodeBlock]:
        """Extract code blocks and associated file paths from Markdown text.

        Args:
            markdown (str | PathLike): Markdown content, or the path of a Markdown file.
            with_text (bool): Whether to include non-code text blocks as well.

        Returns:
            List[CodeBlock]: List of extracted code blocks.

        Raises:
            FileNotFoundError: If a file path was given but is not a regular file.
            ValueError: If the file is larger than MAX_FILE_BYTES.
        """
        blocks: list[CodeBlock] = []

        for part in self._parse(self._read_source(markdown)):
            if part.is_code:
                code = "\n".join(part.lines).rstrip()
                if not code:
                    continue
                blocks.append(
                    CodeBlock(
                        code=code,
                        language=part.language,
                        file_path=part.file_path,
                        extension=self.get_extension(part.language, part.file_path),
                    )
                )
            elif with_text:
                text = "\n".join(self._visible_lines(part)).strip()
                if text:
                    blocks.append(
                        CodeBlock(
                            code=text,
                            language=UNKNOWN,
                            file_path=None,
                            extension=".txt",
                        )
                    )

        logger.debug("Extracted %d block(s) (with_text=%s)", len(blocks), with_text)
        return blocks

    def remove_code_blocks(
        self, markdown: str | os.PathLike[str], keep_file_paths: bool = False
    ) -> str:
        """Remove code blocks from Markdown content, optionally preserving file path lines.

        Args:
            markdown (str | PathLike): Markdown content, or the path of a Markdown file.
            keep_file_paths (bool): Whether to keep file path lines associated with code blocks.

        Returns:
            str: Markdown content with code blocks removed.

        Raises:
            FileNotFoundError: If a file path was given but is not a regular file.
            ValueError: If the file is larger than MAX_FILE_BYTES.
        """
        result: list[str] = []
        for part in self._parse(self._read_source(markdown)):
            if not part.is_code:
                result.extend(self._visible_lines(part, keep_path_line=keep_file_paths))
        return "\n".join(result).rstrip()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from jet.code.main.main_markdown_code_extractor import main

    main()
