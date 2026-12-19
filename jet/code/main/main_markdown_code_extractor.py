"""Extract code blocks from Markdown (a file or plain text) and save everything under OUTPUT_DIR.

Layout of OUTPUT_DIR:
    input/<name>                    copy of the input Markdown ("input.md" when text was passed)
    blocks/NN_<name>                one file per extracted code block (default)
    <detected_paths>/               files saved at detected paths (with --save-at-detected-paths)
    text_only.md                    the Markdown with the code blocks removed
    summary.json                    metadata for every extracted block

Usage:
    python -m jet.code.main.main_markdown_code_extractor answer.md
    python -m jet.code.main.main_markdown_code_extractor "$(cat answer.md)" --with-text
    python -m jet.code.main.main_markdown_code_extractor answer.md --save-at-detected-paths
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from jet.code.markdown_code_extractor import (
    DEFAULT_MAX_LOOKBACK,
    MAX_SOURCE_PATH_LENGTH,
    CodeBlock,
    MarkdownCodeExtractor,
)
from rich.console import Console
from rich.markup import escape

# soft_wrap: never break long paths and links across lines.
console = Console(soft_wrap=True)
error_console = Console(stderr=True, soft_wrap=True)

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_NAME_LENGTH = 40  # longest file name shown in the final listing
INLINE_INPUT_NAME = "input.md"


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract code blocks from Markdown and save all files under an output directory."
    )
    parser.add_argument(
        "source",
        help="Path of a Markdown file, or the Markdown text itself.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Where input and output files are saved (default: %(default)s).",
    )
    parser.add_argument(
        "--with-text",
        action="store_true",
        help="Also save the prose between code blocks as text blocks.",
    )
    parser.add_argument(
        "--keep-file-paths",
        action="store_true",
        help="Keep file-path label lines (e.g. 'File: a.py') in text_only.md.",
    )
    parser.add_argument(
        "--max-lookback",
        type=int,
        default=DEFAULT_MAX_LOOKBACK,
        help="Non-blank lines above a block searched for its file path (default: %(default)s).",
    )
    parser.add_argument(
        "--save-at-detected-paths",
        action="store_true",
        default=False,
        help="Save code blocks at their detected file paths instead of auto-generated names in blocks/.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print one line per saved code block.",
    )
    return parser.parse_args()


def find_input_file(source: str) -> Path | None:
    """Return the existing file `source` points to, or None if it is Markdown text."""
    text = source.strip()
    if not text or "\n" in text or len(text) > MAX_SOURCE_PATH_LENGTH:
        return None
    try:
        path = Path(text).expanduser()
        return path if path.is_file() else None
    except (OSError, RuntimeError):
        return None


def shorten_name(name: str, limit: int = MAX_NAME_LENGTH) -> str:
    """Shorten a base name in the middle and keep its extension: 'long...name.py'."""
    if len(name) <= limit:
        return name
    path = Path(name)
    stem, suffix = path.stem, path.suffix
    keep = limit - len(suffix) - 3  # 3 characters for "..."
    if keep < 2:
        return f"{name[: limit - 3]}..."
    tail = keep // 2
    head = keep - tail
    return f"{stem[:head]}...{stem[-tail:]}{suffix}"


def block_file_name(index: int, block: CodeBlock) -> str:
    """'03_app.py' for a block with a path, '03_block.py' for one without."""
    base = (
        Path(block["file_path"]).name
        if block["file_path"]
        else f"block{block['extension'] or ''}"
    )
    return f"{index:02d}_{base}"


def _is_safe_path(target: Path, base_dir: Path) -> bool:
    """Check if target path is safely within base_dir (no path traversal)."""
    try:
        target.resolve().relative_to(base_dir.resolve())
        return True
    except ValueError:
        return False


def save_input(source: str, input_file: Path | None, output_dir: Path) -> Path:
    input_dir = output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    if input_file:
        target = input_dir / input_file.name
        try:
            shutil.copy2(input_file, target)
        except shutil.SameFileError:
            console.print(f"[dim]Input already saved at {escape(str(target))}[/dim]")
    else:
        target = input_dir / INLINE_INPUT_NAME
        target.write_text(source, encoding="utf-8")

    console.print(f"[green]Saved[/green] input: {escape(str(target))}")
    return target


def save_blocks(
    blocks: list[CodeBlock],
    output_dir: Path,
    verbose: bool = False,
    save_at_detected_paths: bool = False,
) -> list[tuple[CodeBlock, Path]]:
    """Save code blocks to files.

    Args:
        blocks: List of code blocks to save
        output_dir: Directory to save files in
        verbose: Whether to print verbose output
        save_at_detected_paths: If True, save at detected file_path; otherwise use auto-generated names in blocks/

    Returns:
        List of tuples (CodeBlock, saved_file_path)
    """
    if save_at_detected_paths:
        # Save at detected paths directly in output_dir
        saved: list[tuple[CodeBlock, Path]] = []
        path_usage_count: dict[str, int] = {}  # Track how many times each path is used

        for index, block in enumerate(blocks, start=1):
            detected_path = block.get("file_path")

            if detected_path:
                # Try to save at detected path
                target = output_dir / detected_path

                # Security check: ensure path doesn't escape output_dir
                if not _is_safe_path(target, output_dir):
                    if verbose:
                        error_console.print(
                            f"[yellow]Warning:[/yellow] Skipping unsafe path for block {index}: "
                            f"{escape(detected_path)}"
                        )
                    # Fallback to auto-generated name in blocks/
                    blocks_dir = output_dir / "blocks"
                    blocks_dir.mkdir(parents=True, exist_ok=True)
                    target = blocks_dir / block_file_name(index, block)
                else:
                    # Handle conflicts: if path already used, append counter
                    if detected_path in path_usage_count:
                        path_usage_count[detected_path] += 1
                        count = path_usage_count[detected_path]
                        stem = target.stem
                        suffix = target.suffix
                        target = target.with_name(f"{stem}_{count}{suffix}")
                    else:
                        path_usage_count[detected_path] = 1

                    # Create parent directories
                    target.parent.mkdir(parents=True, exist_ok=True)
            else:
                # No detected path, use auto-generated name in blocks/
                blocks_dir = output_dir / "blocks"
                blocks_dir.mkdir(parents=True, exist_ok=True)
                target = blocks_dir / block_file_name(index, block)

            # Write the code
            target.write_text(block["code"] + "\n", encoding="utf-8")

            if verbose:
                rel_path = target.relative_to(output_dir)
                console.print(
                    f"[dim]Block {index} ({escape(block['language'])}, "
                    f"path={escape(repr(block['file_path']))}) -> {escape(str(rel_path))}[/dim]"
                )
            saved.append((block, target))

        console.print(
            f"[green]Saved[/green] {len(saved)} code block file(s) "
            f"(at detected paths where available)"
        )
    else:
        # Original behavior: save all in blocks/ directory
        blocks_dir = output_dir / "blocks"
        blocks_dir.mkdir(parents=True, exist_ok=True)

        saved: list[tuple[CodeBlock, Path]] = []
        for index, block in enumerate(blocks, start=1):
            target = blocks_dir / block_file_name(index, block)
            target.write_text(block["code"] + "\n", encoding="utf-8")
            if verbose:
                console.print(
                    f"[dim]Block {index} ({escape(block['language'])}, "
                    f"path={escape(repr(block['file_path']))}) -> {escape(target.name)}[/dim]"
                )
            saved.append((block, target))

        console.print(
            f"[green]Saved[/green] {len(saved)} code block file(s) in {escape(str(blocks_dir))}"
        )

    return saved


def save_text_only(text: str, output_dir: Path) -> Path:
    target = output_dir / "text_only.md"
    target.write_text(text + "\n", encoding="utf-8")
    console.print(
        f"[green]Saved[/green] text without code blocks: {escape(str(target))}"
    )
    return target


def save_summary(
    input_file: Path | None,
    input_saved: Path,
    block_files: list[tuple[CodeBlock, Path]],
    output_dir: Path,
) -> Path:
    summary = {
        "source": str(input_file) if input_file else "<inline markdown>",
        "input_saved_as": input_saved.relative_to(output_dir).as_posix(),
        "block_count": len(block_files),
        "blocks": [
            {
                "index": index,
                "language": block["language"],
                "file_path": block["file_path"],
                "extension": block["extension"],
                "saved_as": path.relative_to(output_dir).as_posix(),
                "lines": block["code"].count("\n") + 1,
            }
            for index, (block, path) in enumerate(block_files, start=1)
        ],
    }
    target = output_dir / "summary.json"
    target.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    console.print(f"[green]Saved[/green] summary: {escape(str(target))}")
    return target


def main() -> None:
    args = get_args()

    output_dir: Path = args.output_dir
    input_file = find_input_file(args.source)
    source: str | Path = input_file or args.source
    input_label = f"file {input_file}" if input_file else "inline Markdown text"
    console.print(f"[bold cyan]Input:[/bold cyan] {escape(input_label)}")
    console.print(
        f"[bold cyan]Output directory:[/bold cyan] {escape(str(output_dir.resolve()))}"
    )

    # Extract first so a bad input fails before anything is written.
    try:
        extractor = MarkdownCodeExtractor(max_lookback=args.max_lookback)
        blocks = extractor.extract_code_blocks(source, with_text=args.with_text)
        text_only = extractor.remove_code_blocks(
            source, keep_file_paths=args.keep_file_paths
        )
    except (FileNotFoundError, ValueError) as exc:
        error_console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        sys.exit(1)

    if not blocks:
        console.print("[yellow]Warning:[/yellow] No code blocks found")
    else:
        with_path = sum(1 for block in blocks if block["file_path"])
        console.print(
            f"Found [bold]{len(blocks)}[/bold] block(s), {with_path} with a file path"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    input_saved = save_input(args.source, input_file, output_dir)
    block_files = save_blocks(
        blocks,
        output_dir,
        verbose=args.verbose,
        save_at_detected_paths=args.save_at_detected_paths,
    )
    text_saved = save_text_only(text_only, output_dir)
    summary_saved = save_summary(input_file, input_saved, block_files, output_dir)

    # --- Display resource links ---
    console.print("\n[bold]Saved files:[/]")
    for f in sorted(output_dir.rglob("*")):
        if f.is_file():
            rel = f.relative_to(output_dir).as_posix()
            console.print(f"  📄 [link=file://{f.resolve()}]{escape(rel)}[/link]")


if __name__ == "__main__":
    main()
