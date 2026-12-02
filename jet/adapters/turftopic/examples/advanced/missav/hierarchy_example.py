import argparse

import joblib
import pandas as pd
from hdbscan import HDBSCAN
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
from turftopic import ClusteringTopicModel, KeyNMF


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hierarchical Topic Modeling Example",
        epilog="""
Examples:
python hierarchy_example.py juc
python hierarchy_example.py ugss --n-components 3 --n-subtopics 4
python hierarchy_example.py abc123 --random-state 123
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("code", type=str, help="Code for fetching corpus data")
    parser.add_argument(
        "-n",
        "--n-components",
        type=int,
        default=2,
        help="Number of root topics for KeyNMF (default: 2)",
    )
    parser.add_argument(
        "--n-subtopics",
        type=int,
        default=3,
        help="Number of subtopics per division (default: 3)",
    )
    parser.add_argument(
        "--n-reduce-to",
        type=int,
        default=5,
        help="Number of topics after clustering reduction (default: 5)",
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
    return parser.parse_args()


def main(shared_res: SharedResources, args):
    code = args.code
    OUTPUT_DIR = setup_output_dir(__file__, code)

    # Use shared resources
    corpus = shared_res.corpus
    embeddings = shared_res.embeddings
    vectorizer = shared_res.vectorizer

    console.print(
        "[bold cyan]--- KeyNMF Top-Down Hierarchy (Nouns Only) ---[/bold cyan]"
    )
    model_keynmf = KeyNMF(
        n_components=args.n_components,
        top_n=10,
        vectorizer=vectorizer,
        encoder=shared_res.encoder,
        random_state=args.random_state,
    )
    # Pass pre-computed embeddings
    model_keynmf.fit(corpus, embeddings=embeddings)
    console.print("[bold cyan]Root Topics:[/bold cyan]")
    root_topics = model_keynmf.get_topics(top_k=5)
    doc_counts_root = get_topic_doc_counts(model_keynmf, raw_documents=corpus)
    root_topic_data = [
        {
            "topic_id": t[0],
            "keywords": [{"word": w[0], "score": float(w[1])} for w in t[1]],
            "doc_count": doc_counts_root.get(t[0], 0),
        }
        for t in root_topics
    ]
    console.print("\n[bold cyan]Root Topics Summary:[/bold cyan]")
    table = Table(title="KeyNMF Root Topics")
    table.add_column("Topic ID", justify="right", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column("Keywords (with Scores)", style="green")
    for t in root_topic_data:
        keyword_str = ", ".join(
            [f"{k['word']}({k['score']:.3f})" for k in t["keywords"]]
        )
        table.add_row(str(t["topic_id"]), str(t["doc_count"]), keyword_str)
    console.print(table)
    model_keynmf.hierarchy.divide_children(n_subtopics=args.n_subtopics)
    hierarchy_str = str(model_keynmf.hierarchy)
    console.print("\n[bold cyan]After Division:[/bold cyan]")
    console.print(Text.from_ansi(hierarchy_str))
    save_json(
        {"keynmf_hierarchy": Text.from_ansi(hierarchy_str).plain},
        OUTPUT_DIR,
        "keynmf_hierarchy.json",
    )
    rep_docs_keynmf = get_representative_docs_data(
        model_keynmf, raw_documents=corpus, top_k=None
    )
    save_json(rep_docs_keynmf, OUTPUT_DIR, "representative_docs_keynmf.json")
    model_path_keynmf = OUTPUT_DIR / "model_keynmf.joblib"
    joblib.dump(model_keynmf, model_path_keynmf)
    console.print(f"[bold blue]KeyNMF Model saved to:[/bold blue] {model_path_keynmf}")
    console.print(
        "\n[bold cyan]--- Clustering Bottom-Up Hierarchy (Nouns Only) ---[/bold cyan]"
    )
    model_cluster = ClusteringTopicModel(
        n_reduce_to=args.n_reduce_to,
        vectorizer=vectorizer,
        encoder=shared_res.encoder,
        clustering=HDBSCAN(
            min_cluster_size=args.min_cluster_size,
            metric="euclidean",
            cluster_selection_method="eom",
        ),
        random_state=args.random_state,
    )
    # Pass pre-computed embeddings
    model_cluster.fit_predict(corpus, embeddings=embeddings)
    if len(model_cluster.classes_) > 0:
        console.print("[bold cyan]Final Topics:[/bold cyan]")
        final_topics = model_cluster.get_topics(top_k=5)
        doc_counts = get_topic_doc_counts(model_cluster, raw_documents=corpus)
        topic_data = [
            {
                "topic_id": t[0],
                "keywords": [{"word": w[0], "score": float(w[1])} for w in t[1]],
                "doc_count": doc_counts.get(t[0], 0),
            }
            for t in final_topics
        ]
        save_json(topic_data, OUTPUT_DIR, "clustering_topics.json")
        rep_docs_cluster = get_representative_docs_data(
            model_cluster, raw_documents=corpus, top_k=None
        )
        save_json(rep_docs_cluster, OUTPUT_DIR, "representative_docs_clustering.json")
        rows = []
        for t in topic_data:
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
        save_df(df, OUTPUT_DIR, "clustering_topics_summary")
        model_path_cluster = OUTPUT_DIR / "model_clustering.joblib"
        joblib.dump(model_cluster, model_path_cluster)
        console.print(
            f"[bold blue]Clustering Model saved to:[/bold blue] {model_path_cluster}"
        )
        console.print("\n[bold cyan]Clustering Topics Summary:[/bold cyan]")
        table = Table(title="Clustering Topic Analysis Results")
        table.add_column("Topic ID", justify="right", style="cyan")
        table.add_column("Doc Count", justify="center", style="magenta")
        table.add_column("Keywords (with Scores)", style="green")
        for t in topic_data:
            keyword_str = ", ".join(
                [f"{k['word']}({k['score']:.3f})" for k in t["keywords"]]
            )
            table.add_row(str(t["topic_id"]), str(t["doc_count"]), keyword_str)
        console.print(table)
        hierarchy_clust_str = str(model_cluster.hierarchy)
        console.print("\n[bold cyan]Cluster Hierarchy:[/bold cyan]")
        console.print(Text.from_ansi(hierarchy_clust_str))
        save_json(
            {"clustering_hierarchy": Text.from_ansi(hierarchy_clust_str).plain},
            OUTPUT_DIR,
            "clustering_hierarchy.json",
        )
    else:
        console.print("[yellow]No clusters found.[/yellow]")
    print_resource_links(OUTPUT_DIR)


if __name__ == "__main__":
    args = parse_args()
    shared_res = SharedResources(code=args.code)
    main(shared_res, args)
