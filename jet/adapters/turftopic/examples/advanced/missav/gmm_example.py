import argparse
import joblib
import pandas as pd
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
from sklearn.decomposition import PCA
from turftopic import GMM
def parse_args():
    parser = argparse.ArgumentParser(
        description="GMM Topic Modeling Example",
        epilog="""
Examples:
python gmm_example.py juc
python gmm_example.py ugss -n 15
python gmm_example.py abc123 --n-components 20 --random-state 123
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("code", type=str, help="Code for fetching corpus data")
    parser.add_argument(
        "-n",
        "--n-components",
        type=int,
        default=10,
        help="Number of topics (default: 10)",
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
    pca = PCA(n_components=10, random_state=args.random_state)
    model = GMM(
        n_components=args.n_components,
        encoder=shared_res.encoder,
        vectorizer=vectorizer,
        dimensionality_reduction=pca,
        weight_prior="dirichlet",
        feature_importance="c-tf-idf",
        random_state=args.random_state,
    )
    console.print("[bold cyan]Fitting GMM (Nouns Only, No Entities)...[/bold cyan]")
    document_topic_matrix = model.fit_transform(corpus, embeddings=embeddings)
    topics = model.get_topics(top_k=5)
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
    save_json(topic_data, OUTPUT_DIR, "topics.json")
    save_json(rep_docs, OUTPUT_DIR, "representative_docs.json")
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
    save_df(df, OUTPUT_DIR, "topics_summary")
    model_path = OUTPUT_DIR / "model.joblib"
    joblib.dump(model, model_path)
    console.print(f"[bold blue]Model saved to:[/bold blue] {model_path}")
    console.print("\n[bold cyan]Discovered Topics:[/bold cyan]")
    table = Table(title="GMM Topic Analysis Results")
    table.add_column("Topic ID", justify="right", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column("Keywords (with Scores)", style="green")
    for t in topic_data:
        keyword_str = ", ".join(
            [f"{k['word']}({k['score']:.3f})" for k in t["keywords"]]
        )
        table.add_row(str(t["topic_id"]), str(t["doc_count"]), keyword_str)
    console.print(table)
    try:
        console.print("\n[bold cyan]Generating Density Plot...[/bold cyan]")
        fig = model.plot_density(show_points=True)
    except Exception as e:
        console.print(f"[red]Could not plot density: {e}[/red]")
    if not args.no_llm:
        console.print("\n[bold cyan]Analyzing topics with local LLM...[/bold cyan]")
        analyzer = LlamaCppAnalyzer(use_summaries=False)
        analysis = model.analyze_topics(analyzer, use_documents=True)
        df_analysis = analysis.to_df()
        df_analysis["doc_count"] = df_analysis.index.map(lambda x: doc_counts.get(x, 0))
        save_df(df_analysis, OUTPUT_DIR, "llm_analysis")
        console.print(df_analysis)
    else:
        console.print("[yellow]⚠ LLM analysis disabled via --no-llm flag.[/yellow]")
    print_resource_links(OUTPUT_DIR)
if __name__ == "__main__":
    args = parse_args()
    shared_res = SharedResources(code=args.code)
    main(shared_res, args)
