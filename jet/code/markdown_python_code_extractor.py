#!/usr/bin/env python3
"""
Flexible script to extract Python code blocks from various LLM output formats
and save them to files. Supports multiple markdown patterns via pluggable parsers.
"""

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class CodeBlock:
    """Represents an extracted code block with metadata."""

    file_path: str
    code_content: str
    parser_name: str = ""
    line_number: int = 0

    def __post_init__(self):
        """Ensure code ends with newline."""
        if self.code_content and not self.code_content.endswith("\n"):
            self.code_content += "\n"


class CodeBlockParser(ABC):
    """Abstract base class for code block parsers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the parser's name for identification."""
        pass

    @abstractmethod
    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        """
        Parse text and extract code blocks.

        Args:
            text: The input text to parse
            base_dir: Optional base directory for relative paths

        Returns:
            List of extracted CodeBlock objects
        """
        pass

    def _resolve_path(self, file_path: str, base_dir: Optional[str] = None) -> str:
        """Resolve file path, handling absolute vs relative paths."""
        if base_dir and not os.path.isabs(file_path):
            return os.path.join(base_dir, file_path)
        return file_path

    def _ensure_directory(self, file_path: str) -> None:
        """Create directory structure if it doesn't exist."""
        file_dir = os.path.dirname(file_path)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)


class CommentPathParser(CodeBlockParser):
    """
    Parser for code blocks with file path in comment on first line.

    Format:
    ```python
    # /absolute/path/to/file.py
    ...code...
    ```
    """

    @property
    def name(self) -> str:
        return "comment_path"

    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        """Extract code blocks with path comments inside."""
        # Pattern: ```python\n# /path/to/file.py\n...code...\n```
        pattern = r"```python\s*\n(#\s*(/.+?)\s*\n)(.*?)```"
        matches = re.finditer(pattern, text, re.DOTALL)

        blocks = []
        for match in matches:
            file_path_comment = match.group(2).strip()
            code_content = match.group(3).strip()

            # Resolve path
            resolved_path = self._resolve_path(file_path_comment, base_dir)

            blocks.append(
                CodeBlock(
                    file_path=resolved_path,
                    code_content=code_content,
                    parser_name=self.name,
                )
            )

        return blocks


class HeadingPathParser(CodeBlockParser):
    """
    Parser for code blocks with filename in markdown heading before block.

    Format:
    ### **filename.py**
    *Description*

    ```python
    ...code...
    ```
    """

    @property
    def name(self) -> str:
        return "heading_path"

    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        """Extract code blocks with filenames in preceding headings."""
        # Pattern: ### **filename.py** ... optional description ... ```python ... ```
        # Uses lookahead to ensure we capture the code block after the heading
        pattern = r"###\s+\*\*(.+?\.py)\*\*\s*\n(?:[^\n]*\n)*?```python\s*\n(.*?)```"
        matches = re.finditer(pattern, text, re.DOTALL)

        blocks = []
        for match in matches:
            filename = match.group(1).strip()
            code_content = match.group(2).strip()

            # Resolve path (filenames are relative)
            resolved_path = self._resolve_path(filename, base_dir or ".")

            blocks.append(
                CodeBlock(
                    file_path=resolved_path,
                    code_content=code_content,
                    parser_name=self.name,
                )
            )

        return blocks


class HybridPathParser(CodeBlockParser):
    """
    Parser that handles both heading and comment path formats.
    Prioritizes comment path if present, falls back to heading.

    Format variations:
    1. ### **filename.py** + ```python\n# /full/path.py\n...```
    2. ### **filename.py** + ```python\n...``` (no comment)
    3. Just ```python\n# /full/path.py\n...``` (no heading)
    """

    @property
    def name(self) -> str:
        return "hybrid"

    def parse(self, text: str, base_dir: Optional[str] = None) -> list[CodeBlock]:
        """Extract code blocks using hybrid approach."""
        # First, try to find all code blocks with their context
        # This pattern captures optional heading before code block
        pattern = r"(?:###\s+\*\*(.+?\.py)\*\*\s*\n(?:[^\n]*\n)*?)?```python\s*\n(?:(#\s*(/.+?)\s*\n))?(.*?)```"
        matches = re.finditer(pattern, text, re.DOTALL)

        blocks = []
        for match in matches:
            heading_filename = match.group(1)
            comment_path = match.group(3)
            code_content = match.group(4).strip()

            # Determine file path with priority: comment > heading
            if comment_path:
                # Use absolute/relative path from comment
                file_path = self._resolve_path(comment_path.strip(), base_dir)
            elif heading_filename:
                # Use filename from heading
                file_path = self._resolve_path(
                    heading_filename.strip(), base_dir or "."
                )
            else:
                # Skip blocks without any path information
                continue

            blocks.append(
                CodeBlock(
                    file_path=file_path,
                    code_content=code_content,
                    parser_name=self.name,
                )
            )

        return blocks


class ExtractorEngine:
    """
    Main engine that orchestrates multiple parsers.
    Tries parsers in order and merges results.
    """

    def __init__(self, base_dir: Optional[str] = None):
        """
        Initialize the extractor engine.

        Args:
            base_dir: Base directory for relative paths
        """
        self.base_dir = base_dir
        self.parsers: list[CodeBlockParser] = []
        self.created_files: list[str] = []

    def register_parser(self, parser: CodeBlockParser) -> None:
        """Register a parser to be used during extraction."""
        self.parsers.append(parser)
        print(f"Registered parser: {parser.name}")

    def extract(self, text: str) -> list[str]:
        """
        Extract code blocks using all registered parsers.

        Args:
            text: Input text containing code blocks

        Returns:
            List of created file paths
        """
        if not text.strip():
            print("No input provided.")
            return []

        all_blocks: list[CodeBlock] = []

        # Try each parser
        for parser in self.parsers:
            try:
                blocks = parser.parse(text, self.base_dir)
                if blocks:
                    print(f"Parser '{parser.name}' found {len(blocks)} block(s)")
                    all_blocks.extend(blocks)
            except Exception as e:
                print(f"Warning: Parser '{parser.name}' failed: {e}")
                continue

        if not all_blocks:
            print("No code blocks found.")
            return []

        # Deduplicate by file path (keep first occurrence)
        seen_paths = set()
        unique_blocks = []
        for block in all_blocks:
            if block.file_path not in seen_paths:
                seen_paths.add(block.file_path)
                unique_blocks.append(block)

        # Save files
        self.created_files = []
        for block in unique_blocks:
            try:
                self._save_block(block)
            except Exception as e:
                print(f"Error saving {block.file_path}: {e}")
                continue

        return self.created_files

    def _save_block(self, block: CodeBlock) -> None:
        """Save a single code block to file."""
        # Ensure directory exists
        self._ensure_directory_exists(block.file_path)

        # Write code to file
        with open(block.file_path, "w", encoding="utf-8") as f:
            f.write(block.code_content)

        self.created_files.append(block.file_path)
        print(f"Created: {block.file_path} (via {block.parser_name})")

    def _ensure_directory_exists(self, file_path: str) -> None:
        """Create directory structure if needed."""
        file_dir = os.path.dirname(file_path)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)


def create_default_engine(base_dir: Optional[str] = None) -> ExtractorEngine:
    """
    Create an engine with default parsers registered.

    Args:
        base_dir: Base directory for relative paths

    Returns:
        Configured ExtractorEngine instance
    """
    engine = ExtractorEngine(base_dir=base_dir)

    # Register parsers in priority order
    # Hybrid parser handles both formats, so it goes first
    engine.register_parser(HybridPathParser())

    # Individual parsers for specific formats
    engine.register_parser(CommentPathParser())
    engine.register_parser(HeadingPathParser())

    return engine


def main():
    """Main function to process input."""
    import argparse
    import sys

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Extract Python code blocks from LLM output and save to files."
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

    args = parser.parse_args()

    # Determine base directory
    base_dir = args.output_dir or args.base_dir

    # Read input
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print(
            "Paste your LLM response (press Ctrl+D on Unix/Mac or Ctrl+Z on Windows when done):"
        )
        text = sys.stdin.read()

    # Create engine and extract
    engine = create_default_engine(base_dir=base_dir)
    created_files = engine.extract(text)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Successfully created {len(created_files)} file(s)")
    print(f"{'=' * 60}")
    for file_path in created_files:
        print(f"  ✓ {file_path}")


if __name__ == "__main__":
    main()
