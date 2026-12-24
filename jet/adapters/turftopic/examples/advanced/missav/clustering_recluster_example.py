import argparse
import joblib
import pandas as pd
from hdbscan import HDBSCAN
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.examples.advanced.missav.shared_resources import (
    SharedResources,
)
from jet.adapters.turftopic.examples.advanced.missav.utils import (
    console,
    get_representative_docs_data,
    get_topic_doc_counts,
    print_resource_links,
    save_df,
    save_json,
    setup_output_dir,
)
from rich.table import Table
from rich.text import Text
from turftopic import ClusteringTopicModel
def parse_args():
    parser = argparse.ArgumentParser(
        description="Clustering Topic Model with Reclustering Example",
        epilog="""
Examples:
python clustering_recluster_example.py juc
python clustering_recluster_example.py ugss --n-reduce-to 5 --min-cluster-size 3
python clustering_recluster_example.py abc123 --random-state 123
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("code", type=str, help="Code for fetching corpus data")
    parser.add_argument(
        "--n-reduce-to",
        type=int,
        default=5,
        help="Number of topics after reclustering (default: 5)",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=2,
        help="Minimum cluster size for HDBSCAN (default: 2)",
    )
    parser.add_argument(
        "-r",
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM-based topic analysis",
    )
    return parser.parse_args()
def main(shared_res: SharedResources, args):
    code = args.code
    OUTPUT_DIR = setup_output_dir(__file__, code)
    corpus = shared_res.corpus
    embeddings = shared_res.embeddings
    vectorizer = shared_res.vectorizer
    model = ClusteringTopicModel(
        feature_importance="centroid",
        vectorizer=vectorizer,
        encoder=shared_res.encoder,
        clustering=HDBSCAN(
            min_cluster_size=args.min_cluster_size,
            metric="euclidean",
            cluster_selection_method="eom",
        ),
        random_state=args.random_state,
    )
    console.print(
        "[bold cyan]--- Step 1: Initial Clustering (Nouns Only) ---[/bold cyan]"
    )
    labels = model.fit_predict(corpus, embeddings=embeddings)
    initial_count = len(model.classes_)
    console.print(f"Initial raw topics found: {initial_count}")
    initial_topics = model.get_topics(top_k=5)
    doc_counts_initial = get_topic_doc_counts(model, raw_documents=corpus)
    initial_data = [
        {
            "topic_id": t[0],
            "keywords": [{"word": w[0], "score": float(w[1])} for w in t[1]],
            "doc_count": doc_counts_initial.get(t[0], 0),
        }
        for t in initial_topics
    ]
    save_json(initial_data, OUTPUT_DIR, "initial_topics.json")
    rep_docs_initial = get_representative_docs_data(
        model, raw_documents=corpus, top_k=None
    )
    save_json(rep_docs_initial, OUTPUT_DIR, "representative_docs_initial.json")
    console.print("\n[bold cyan]Initial Topics:[/bold cyan]")
    table = Table(title="Initial Topic Analysis Results")
    table.add_column("Topic ID", justify="right", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column("Keywords (with Scores)", style="green")
    for t in initial_data:
        keyword_str = ", ".join(
            [f"{k['word']}({k['score']:.3f})" for k in t["keywords"]]
        )
        table.add_row(str(t["topic_id"]), str(t["doc_count"]), keyword_str)
    console.print(table)
    console.print(
        "\n[bold cyan]--- Step 2: Reclustering (Merging to {} topics) ---[/bold cyan]".format(
            args.n_reduce_to
        )
    )
    model.reduce_topics(
        n_reduce_to=args.n_reduce_to, reduction_method="average", metric="cosine"
    )
    final_count = len(model.classes_)
    console.print(f"Final topics after merging: {final_count}")
    final_topics = model.get_topics(top_k=5)
    doc_counts_final = get_topic_doc_counts(model, raw_documents=corpus)
    final_data = [
        {
            "topic_id": t[0],
            "keywords": [{"word": w[0], "score": float(w[1])} for w in t[1]],
            "doc_count": doc_counts_final.get(t[0], 0),
        }
        for t in final_topics
    ]
    save_json(final_data, OUTPUT_DIR, "final_topics.json")
    rep_docs_final = get_representative_docs_data(
        model, raw_documents=corpus, top_k=None
    )
    save_json(rep_docs_final, OUTPUT_DIR, "representative_docs_final.json")
    rows = []
    for t in final_data:
        rows.append(
            {
                "topic_id": t["topic_id"],
                "doc_count": t["doc_count"],
                "keywords": ", ".join([k["word"] for k in t["keywords"]]),
                "keyword_scores": ", ".join(
                    [f"{k['word']}({k['score']:.3f})" for k in t["keywords"]]
                ),
            }
        )
    df = pd.DataFrame(rows)
    save_df(df, OUTPUT_DIR, "topics_summary")
    model_path = OUTPUT_DIR / "model.joblib"
    joblib.dump(model, model_path)
    console.print(f"[bold blue]Model saved to:[/bold blue] {model_path}")
    console.print(
        "\n[bold cyan]Final Topics with Document Counts & Scores:[/bold cyan]"
    )
    table = Table(title="Final Topic Analysis Results")
    table.add_column("Topic ID", justify="right", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column("Keywords (with Scores)", style="green")
    for t in final_data:
        keyword_str = ", ".join(
            [f"{k['word']}({k['score']:.3f})" for k in t["keywords"]]
        )
        table.add_row(str(t["topic_id"]), str(t["doc_count"]), keyword_str)
    console.print(table)
    console.print("\n[bold cyan]Hierarchy after merging:[/bold cyan]")
    hierarchy_str = str(model.hierarchy)
    console.print(Text.from_ansi(hierarchy_str))
    save_json(
        {"hierarchy": Text.from_ansi(hierarchy_str).plain}, OUTPUT_DIR, "hierarchy.json"
    )
    if not args.no_llm:
        console.print("\n[bold cyan]Analyzing topics with local LLM...[/bold cyan]")
        analyzer = LlamaCppAnalyzer(use_summaries=False)
        analysis = model.analyze_topics(analyzer, use_documents=True)
        df_analysis = analysis.to_df()
        df_analysis["doc_count"] = df_analysis.index.map(
            lambda x: doc_counts_final.get(x, 0)
        )
        save_df(df_analysis, OUTPUT_DIR, "llm_analysis")
        console.print(df_analysis)
    else:
        console.print("[yellow]⚠ LLM analysis disabled via --no-llm flag.[/yellow]")
    print_resource_links(OUTPUT_DIR)
if __name__ == "__main__":
    args = parse_args()
    shared_res = SharedResources(code=args.code)
    main(shared_res, args)
