import argparse
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, get_args

from rich.console import Console

logger = logging.getLogger(__name__)

console = Console()

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem

CellType = Literal["markdown", "code", "raw"]
ALL_CELL_TYPES: tuple[CellType, ...] = get_args(CellType)


def _source_to_text(source: Any) -> str:
    """Normalize a notebook cell's `source` field to a single string."""
    if isinstance(source, list):
        return "".join(source)
    return source or ""


def load_notebook(notebook_path: str) -> Dict[str, Any]:
    """Load a notebook JSON file, returning {} on error."""
    try:
        with open(notebook_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error reading notebook {notebook_path}: {str(e)}")
        return {}


def extract_cells(
    notebook: Dict[str, Any],
    cell_types: Optional[Iterable[CellType]] = None,
    skip_empty: bool = True,
) -> List[Dict[str, Any]]:
    """
    Extract cells from a loaded notebook dict.

    Args:
        notebook: The parsed notebook JSON.
        cell_types: Which cell types to include (e.g. {"markdown", "code"}).
                    None means include all known types.
        skip_empty: Drop cells whose source is whitespace-only.

    Returns a list of dicts with keys:
      - index: original cell index in the notebook
      - cell_type: "markdown" | "code" | "raw"
      - raw: original source text (unformatted)
      - formatted: cell rendered as markdown (code wrapped in ```python fences)
    """
    allowed: set[CellType] = (
        set(cell_types) if cell_types is not None else set(ALL_CELL_TYPES)
    )
    cells: List[Dict[str, Any]] = []

    for idx, cell in enumerate(notebook.get("cells", [])):
        cell_type = cell.get("cell_type", "")
        if cell_type not in allowed:
            continue

        raw = _source_to_text(cell.get("source", []))
        if skip_empty and not raw.strip():
            continue

        if cell_type == "markdown":
            formatted = raw.strip()
        elif cell_type == "code":
            formatted = f"```python\n{raw.rstrip()}\n```"
        elif cell_type == "raw":
            formatted = raw.strip()
        else:
            formatted = raw.strip()

        cells.append(
            {
                "index": idx,
                "cell_type": cell_type,
                "raw": raw,
                "formatted": formatted,
            }
        )

    return cells


def convert_notebook_to_markdown(
    notebook_path: str,
    cell_types: Optional[Iterable[CellType]] = None,
    skip_empty: bool = True,
) -> str:
    """
    Convert a Jupyter notebook (.ipynb) to a single markdown string.
    """
    notebook = load_notebook(notebook_path)
    if not notebook:
        return ""

    cells = extract_cells(notebook, cell_types=cell_types, skip_empty=skip_empty)
    if not cells:
        return ""

    parts = [cell["formatted"] for cell in cells]
    result = "\n\n".join(parts)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Jupyter notebook(s) to markdown format."
    )
    parser.add_argument(
        "notebooks",
        nargs="+",
        help="Path(s) to the .ipynb file(s) to convert",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--per-cell",
        action="store_true",
        help="Save each cell as a separate markdown file instead of one combined file",
    )
    parser.add_argument(
        "--cell-types",
        nargs="+",
        choices=ALL_CELL_TYPES,
        default=list(ALL_CELL_TYPES),
        metavar="TYPE",
        help=(
            "Cell types to include in markdown/formatted output "
            f"(choices: {', '.join(ALL_CELL_TYPES)}; default: all)"
        ),
    )
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Include whitespace-only cells (default: skip them)",
    )
    args = parser.parse_args()

    skip_empty = not args.include_empty
    cell_types: set[CellType] = set(args.cell_types)

    # Prepare output directory
    output_dir: Path = args.output_dir
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    for notebook_path in args.notebooks:
        src = Path(notebook_path)
        if not src.exists():
            console.print(f"[red]Not found:[/red] {src}")
            continue

        console.print(f"[cyan]Converting:[/cyan] {src}")

        notebook = load_notebook(str(src))
        if not notebook:
            console.print(f"[yellow]Could not read[/yellow] {src}")
            continue

        # Untouched notebook cells array, written verbatim
        raw_cells = notebook.get("cells", [])
        cells = extract_cells(notebook, cell_types=cell_types, skip_empty=skip_empty)

        # Per-notebook subdirectory so multiple notebooks don't collide
        nb_dir = output_dir / src.stem
        nb_dir.mkdir(parents=True, exist_ok=True)

        # Always write the raw (verbatim) and formatted JSON sidecars
        raw_file = nb_dir / "raw_cells.json"
        raw_file.write_text(
            json.dumps(raw_cells, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(
            f"  [green]Saved:[/green] {raw_file.name} ({len(raw_cells)} cells)"
        )

        formatted_payload = [
            {
                "index": c["index"],
                "cell_type": c["cell_type"],
                "markdown": c["formatted"],
            }
            for c in cells
        ]
        formatted_file = nb_dir / "formatted_cells.json"
        formatted_file.write_text(
            json.dumps(formatted_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(
            f"  [green]Saved:[/green] {formatted_file.name} "
            f"({len(formatted_payload)} cells)"
        )

        # Then write the markdown output (combined or per-cell)
        if args.per_cell:
            for cell in cells:
                out_file = nb_dir / f"{cell['index']:03d}_{cell['cell_type']}.md"
                out_file.write_text(cell["formatted"] + "\n", encoding="utf-8")
                console.print(
                    f"  [green]Saved:[/green] {out_file.name} "
                    f"({len(cell['formatted']):,} chars)"
                )
        else:
            markdown = "\n\n".join(c["formatted"] for c in cells)
            markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
            out_file = nb_dir / f"{src.stem}.md"
            out_file.write_text(markdown, encoding="utf-8")
            console.print(f"[green]Saved:[/green] {out_file} ({len(markdown):,} chars)")

    # --- Display resource links ---
    console.print(f"\n[bold]Saved files:[/]")
    for f in sorted(output_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(output_dir)
        console.print(f"  📄 [link=file://{f.resolve()}]{rel}[/link]")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
