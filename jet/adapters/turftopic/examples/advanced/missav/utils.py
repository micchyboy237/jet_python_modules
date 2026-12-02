# jet/adapters/turftopic/examples/advanced/missav/utils.py

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def setup_output_dir(script_path: str, code: str) -> Path:
    """Creates a clean output directory based on the script name."""
    output_dir = Path(script_path).parent / "generated" / Path(script_path).stem
    output_dir = output_dir / code
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[bold blue]Output Directory:[/bold blue] {output_dir}")
    return output_dir


def _convert_for_json(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        # Convert keys to string if they are numpy integers/floats
        return {
            str(k)
            if isinstance(k, (np.integer, np.floating))
            else k: _convert_for_json(v)
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [_convert_for_json(i) for i in obj]
    elif isinstance(obj, tuple):
        return tuple(_convert_for_json(i) for i in obj)
    elif isinstance(obj, np.ndarray):
        return _convert_for_json(obj.tolist())
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def save_json(data: Any, path: Path, filename: str) -> Path:
    """Saves data as JSON, handling numpy types in keys and values."""
    filepath = path / filename
    # Pre-process data to convert numpy types
    clean_data = _convert_for_json(data)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(clean_data, f, indent=2, default=str, ensure_ascii=False)
    return filepath


def save_df(df: pd.DataFrame, path: Path, filename: str) -> Path:
    """Saves DataFrame as CSV and JSON."""
    csv_path = path / f"{filename}.csv"
    json_path = path / f"{filename}.json"
    df.to_csv(csv_path, index=False)
    # Convert DataFrame records to ensure numpy types are handled
    records = df.to_dict(orient="records")
    save_json(records, path, f"{filename}.json")
    return csv_path


def get_topic_doc_counts(
    model, raw_documents: List[str] | None = None
) -> Dict[int, int]:
    """Calculates the number of representative documents per topic."""
    counts = {}
    try:
        classes = getattr(model, "classes_", range(model.components_.shape[0]))
        if raw_documents is None:
            raw_documents = getattr(model, "corpus", None)
        if raw_documents is None:
            return {cls: 0 for cls in classes}

        n_docs = len(raw_documents)
        for cls in classes:
            try:
                docs = model.get_top_documents(
                    raw_documents=raw_documents, top_k=n_docs
                )
                if hasattr(model, "classes_"):
                    idx = list(model.classes_).index(cls)
                else:
                    idx = cls
                if idx < len(docs):
                    counts[cls] = len(docs[idx])
                else:
                    counts[cls] = 0
            except Exception as e:
                console.print(
                    f"[red]Error calculating count for topic {cls}: {e}[/red]"
                )
                counts[cls] = 0
    except Exception as e:
        console.print(f"[red]Global error in get_topic_doc_counts: {e}[/red]")
    return counts


def get_representative_docs_data(
    model, raw_documents: List[str], top_k: int | None = None
) -> Dict[int, List[Dict]]:
    """Extracts representative documents and their scores for all topics."""
    rep_docs_data = {}
    try:
        classes = getattr(model, "classes_", range(model.components_.shape[0]))
        dtm = getattr(model, "document_topic_matrix", None)
        if dtm is None or raw_documents is None:
            return rep_docs_data

        n_docs = len(raw_documents)
        k = top_k if top_k is not None else n_docs

        for cls in classes:
            try:
                if hasattr(model, "classes_"):
                    idx = list(model.classes_).index(cls)
                else:
                    idx = cls

                topic_scores = dtm[:, idx]
                top_indices = np.argsort(-topic_scores)[:k]

                docs_list = []
                for doc_idx in top_indices:
                    if topic_scores[doc_idx] > 0:
                        docs_list.append(
                            {
                                "text": raw_documents[doc_idx],
                                "score": float(topic_scores[doc_idx]),
                            }
                        )
                rep_docs_data[cls] = docs_list
            except Exception:
                continue
    except Exception:
        pass
    return rep_docs_data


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
