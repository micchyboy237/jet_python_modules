#!/usr/bin/env python3
"""Main CLI entry point for extracting code blocks from Markdown files.

This module provides a command-line interface to extract code blocks from
Markdown files, saving them as individual files with appropriate extensions.
It also generates a version of the Markdown file with code blocks removed.

Usage Examples:
    # Extract code blocks from a single Markdown file
    $ python main_markdown_code_extractor.py README.md

    # Specify a custom output directory
    $ python main_markdown_code_extractor.py docs/guide.md --output-dir extracted_code

    # Include prose text interleaved with code blocks
    $ python main_markdown_code_extractor.py tutorial.md --with-text

    # Process all Markdown files in a directory
    $ python main_markdown_code_extractor.py ./documentation

    # Keep file path comment lines when removing code blocks
    $ python main_markdown_code_extractor.py notes.md --keep-file-paths

    # Customize the lookback distance for file path detection
    $ python main_markdown_code_extractor.py article.md --max-lookback 20

Output:
    All extracted code blocks are saved as individual files with appropriate
    extensions based on their language or file path. A version of the original
    Markdown file with code blocks removed is also saved with '_no_code' suffix.

    At the end of processing, a summary shows all saved files with shortened
    base names and clickable resource links.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from console import Console
from jet.code.markdown_code_extractor import MarkdownCodeExtractor

console = Console()

OUTPUT_DIR = Path("output")


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract code blocks from Markdown files"
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to input Markdown file or directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR),
        help=f"Directory to save output files (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--with-text",
        action="store_true",
        help="Include prose text interleaved with code blocks",
    )
    parser.add_argument(
        "--keep-file-paths",
        action="store_true",
        help="Keep file path comment lines when removing code blocks",
    )
    parser.add_argument(
        "--max-lookback",
        type=int,
        default=10,
        help="Maximum number of non-blank lines to look back for file paths (default: 10)",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point for the markdown code extractor CLI."""
    args = get_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]Markdown Code Extractor[/bold]")
    console.print(f"Output directory: {output_dir.absolute()}")
    console.print()

    extractor = MarkdownCodeExtractor(max_lookback=args.max_lookback)

    input_path = Path(args.input)
    saved_files: list[Path] = []

    if input_path.is_file():
        console.print(f"[cyan]Processing file:[/cyan] {input_path}")
        files_to_process = [input_path]
    elif input_path.is_dir():
        console.print(f"[cyan]Processing directory:[/cyan] {input_path}")
        files_to_process = sorted(input_path.rglob("*.md"))
        if not files_to_process:
            console.print("[yellow]No Markdown files found in directory.[/yellow]")
            return
    else:
        console.print(f"[red]Error:[/red] Input path does not exist: {input_path}")
        sys.exit(1)

    for md_file in files_to_process:
        console.print(f"\n[green]→[/green] Processing: {md_file.name}")

        try:
            # Extract code blocks
            code_blocks = extractor.extract_code_blocks(
                md_file, with_text=args.with_text
            )

            if code_blocks:
                console.print(f"  Found {len(code_blocks)} code block(s)")

                # Save each code block as a separate file
                for idx, block in enumerate(code_blocks, start=1):
                    language = block.get("language", "unknown")
                    file_path = block.get("file_path")
                    extension = block.get("extension")

                    # Determine filename
                    if file_path:
                        base_name = Path(file_path).stem
                        ext = extension or Path(file_path).suffix.lstrip(".") or "txt"
                    else:
                        base_name = f"block_{idx}"
                        ext = extension or "txt"

                    filename = f"{base_name}.{ext}"
                    output_file = output_dir / filename

                    # Handle duplicate filenames
                    counter = 1
                    while output_file.exists():
                        if file_path:
                            filename = f"{base_name}_{counter}.{ext}"
                        else:
                            filename = f"block_{idx}_{counter}.{ext}"
                        output_file = output_dir / filename
                        counter += 1

                    # Write code content
                    output_file.write_text(block["code"], encoding="utf-8")
                    saved_files.append(output_file)

                    lang_display = language if language else "unknown"
                    console.print(f"  ✓ Saved: {filename} ({lang_display})")
            else:
                console.print("  [yellow]No code blocks found.[/yellow]")

            # Also save the markdown with code blocks removed
            markdown_without_code = extractor.remove_code_blocks(
                md_file, keep_file_paths=args.keep_file_paths
            )

            no_code_filename = f"{md_file.stem}_no_code.md"
            no_code_file = output_dir / no_code_filename

            # Handle duplicates
            counter = 1
            while no_code_file.exists():
                no_code_filename = f"{md_file.stem}_no_code_{counter}.md"
                no_code_file = output_dir / no_code_filename
                counter += 1

            no_code_file.write_text(markdown_without_code, encoding="utf-8")
            saved_files.append(no_code_file)
            console.print(f"  ✓ Saved: {no_code_filename} (markdown without code)")

        except Exception as e:
            console.print(f"  [red]Error processing {md_file.name}: {e}[/red]")
            continue

    # Show summary of all saved files
    console.print("\n" + "=" * 60)
    console.print("[bold]Saved Files Summary[/bold]")
    console.print("=" * 60)

    if saved_files:
        for file_path in saved_files:
            # Get shortened base name
            relative_path = file_path.relative_to(output_dir)
            short_name = str(relative_path)

            # Create clickable resource link
            absolute_url = file_path.absolute().as_uri()

            console.print(f"  • {short_name}")
            console.print(f"    Link: [link={absolute_url}]{absolute_url}[/link]")
    else:
        console.print("  [yellow]No files were saved.[/yellow]")

    console.print(f"\n[bold]Total files saved:[/bold] {len(saved_files)}")
    console.print(f"[bold]Output directory:[/bold] {output_dir.absolute()}")


if __name__ == "__main__":
    main()
