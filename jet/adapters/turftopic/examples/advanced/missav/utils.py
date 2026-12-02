import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def setup_output_dir(script_path: str) -> Path:
    """Creates a clean output directory based on the script name."""
    output_dir = Path(script_path).parent / "generated" / Path(script_path).stem
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[bold blue]Output Directory:[/bold blue] {output_dir}")
    return output_dir


def save_json(data: Any, path: Path, filename: str) -> Path:
    """Saves data as JSON."""
    filepath = path / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return filepath


def save_df(df: pd.DataFrame, path: Path, filename: str) -> Path:
    """Saves DataFrame as CSV and JSON."""
    csv_path = path / f"{filename}.csv"
    json_path = path / f"{filename}.json"
    df.to_csv(csv_path, index=False)
    save_json(df.to_dict(orient="records"), path, f"{filename}.json")
    return csv_path


def get_topic_doc_counts(model, raw_documents: List[str] = None) -> Dict[int, int]:
    """Calculates the number of representative documents per topic."""
    counts = {}
    try:
        classes = getattr(model, "classes_", range(model.components_.shape[0]))

        # If raw_documents are not provided, try to get them from the model if available
        # Note: KeyNMF stores top_documents during fit_transform, but get_top_documents
        # often requires the raw corpus to be passed explicitly if it wasn't stored
        # in a standard 'corpus' attribute accessible by this method.
        if raw_documents is None:
            raw_documents = getattr(model, "corpus", None)

        for cls in classes:
            try:
                # Pass raw_documents explicitly to avoid ValueError
                docs = model.get_top_documents(raw_documents=raw_documents, top_k=1000)

                if hasattr(model, "classes_"):
                    idx = list(model.classes_).index(cls)
                else:
                    idx = cls

                if idx < len(docs):
                    counts[cls] = len(docs[idx])
                else:
                    counts[cls] = 0
            except Exception as e:
                # Optional: Print error for debugging if needed
                # console.print(f"[red]Error calculating count for topic {cls}: {e}[/red]")
                counts[cls] = 0
    except Exception:
        pass
    return counts


def print_resource_links(output_dir: Path):
    """Prints clickable links to all generated files."""
    console.print("\n[bold green]Generated Resources:[/bold green]")
    table = Table(show_header=False, box=None)
    for file_path in sorted(output_dir.rglob("*")):
        if file_path.is_file():
            relative_path = file_path.relative_to(output_dir.parent)
            display_name = file_path.name
            if len(display_name) > 30:
                display_name = display_name[:27] + "..."
            link_str = f"[link=file://{file_path.resolve()}]{display_name}[/link]"
            table.add_row(link_str, f"[dim]{file_path.suffix.upper()[1:]}[/dim]")
    console.print(table)
