import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from jet.adapters.llama_cpp.config import LLM_MODEL
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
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


def save_json(data: Any, path: Path, filename: str) -> Path:
    """Saves data as JSON."""
    filepath = path / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    return filepath


def save_df(df: pd.DataFrame, path: Path, filename: str) -> Path:
    """Saves DataFrame as CSV and JSON."""
    csv_path = path / f"{filename}.csv"
    json_path = path / f"{filename}.json"
    df.to_csv(csv_path, index=False)
    save_json(df.to_dict(orient="records"), path, f"{filename}.json")
    return csv_path


def get_topic_doc_counts(
    model, raw_documents: List[str] | None = None
) -> Dict[int, int]:
    """Calculates the number of representative documents per topic.
    If top_k is not specified, it retrieves all documents with a positive score.
    """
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


def save_topic_outputs(
    model,
    corpus: List[str],
    output_dir: Path,
    top_k: int = 5,
    prefix: str = "",
    save_model: bool = True,
):
    """Saves topics, representative docs, summary, model, and prints a table.

    Returns (topic_data, doc_counts).
    """
    console.log(f"[dim]Saving outputs (prefix='{prefix}')...[/dim]")
    topics = model.get_topics(top_k=top_k)
    doc_counts = get_topic_doc_counts(model, raw_documents=corpus)
    topic_data = [
        {
            "topic_id": t[0],
            "keywords": [{"word": w[0], "score": float(w[1])} for w in t[1]],
            "doc_count": doc_counts.get(t[0], 0),
        }
        for t in topics
    ]
    rep_docs = get_representative_docs_data(model, raw_documents=corpus, top_k=None)
    rep_docs = {int(k): v for k, v in rep_docs.items()}  # JSON-safe keys

    save_json(topic_data, output_dir, f"{prefix}topics.json")
    save_json(rep_docs, output_dir, f"{prefix}representative_docs.json")

    df = pd.DataFrame(
        [
            {
                "topic_id": t["topic_id"],
                "doc_count": t["doc_count"],
                "keywords": ", ".join(k["word"] for k in t["keywords"]),
                "keyword_scores": ", ".join(
                    f"{k['word']}({k['score']:.3f})" for k in t["keywords"]
                ),
            }
            for t in topic_data
        ]
    )
    save_df(df, output_dir, f"{prefix}topics_summary")

    if save_model:
        model_path = output_dir / "model.joblib"
        try:
            joblib.dump(model, model_path)
            console.print(f"[bold blue]Model saved to:[/bold blue] {model_path}")
        except Exception as e:
            console.print(f"[yellow]Could not save model: {e}[/yellow]")

    table = Table(title=f"Topic Analysis Results {prefix.strip('_')}".strip())
    table.add_column("Topic ID", justify="right", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column("Keywords (with Scores)", style="green")
    for t in topic_data:
        kw = ", ".join(f"{k['word']}({k['score']:.3f})" for k in t["keywords"])
        table.add_row(str(t["topic_id"]), str(t["doc_count"]), kw)
    console.print(table)
    return topic_data, doc_counts


def analyze_with_llm(
    model,
    output_dir: Path,
    doc_counts: Dict[int, int],
    llm_model: str = LLM_MODEL,
    use_summaries: bool = False,
    use_documents: bool = True,
):
    """Names/describes topics with the local LLM and saves the result."""
    console.print("[bold cyan]\nAnalyzing topics with local LLM...[/bold cyan]")
    console.log(
        f"[dim]LLM={llm_model}, use_summaries={use_summaries}, "
        f"use_documents={use_documents}[/dim]"
    )
    analyzer = LlamaCppAnalyzer(model_name=llm_model, use_summaries=use_summaries)
    analysis = model.analyze_topics(analyzer, use_documents=use_documents)
    df = analysis.to_df()
    df["doc_count"] = df.index.map(lambda x: doc_counts.get(x, 0))
    save_df(df, output_dir, "llm_analysis")
    console.print(df)
    return df


def save_plot(fig, output_dir: Path, filename: str):
    """Saves a plotly figure as HTML. Skips quietly if not possible."""
    try:
        path = output_dir / f"{filename}.html"
        fig.write_html(str(path))
        console.print(f"[bold blue]Plot saved to:[/bold blue] {path}")
    except Exception as e:
        console.print(f"[yellow]Could not save plot '{filename}': {e}[/yellow]")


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
