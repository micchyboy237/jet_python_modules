from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    add_analysis_args,
    add_clustering_args,
    build_cluster_model,
    build_encoder,
    build_parser,
    build_vectorizer,
    run_analysis,
    start_run,
)
from jet.adapters.turftopic.examples.advanced.missav2.utils import (
    console,
    print_resource_links,
    save_json,
    save_topic_outputs,
)
from rich.text import Text


def parse_args():
    parser = build_parser(
        "Clustering + Reclustering Example", "clustering_recluster_example.py"
    )
    add_clustering_args(parser, n_reduce_to=5)
    add_analysis_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    # n_reduce_to stays None here: merging is done as a separate Step 2 below.
    model = build_cluster_model(args, build_encoder(args), build_vectorizer(args))

    console.print(
        "[bold cyan]--- Step 1: Initial Clustering (Nouns Only) ---[/bold cyan]"
    )
    model.fit_predict(corpus)
    console.print(f"Initial raw topics found: {len(model.classes_)}")
    save_topic_outputs(
        model, corpus, output_dir, top_k=args.top_k, prefix="initial_", save_model=False
    )

    console.print(
        f"[bold cyan]\n--- Step 2: Reclustering (Merging to {args.n_reduce_to} topics) ---[/bold cyan]"
    )
    model.reduce_topics(
        n_reduce_to=args.n_reduce_to,
        reduction_method=args.reduction_method,
        metric=args.reduction_metric,
    )
    console.print(f"Final topics after merging: {len(model.classes_)}")
    _, doc_counts = save_topic_outputs(
        model, corpus, output_dir, top_k=args.top_k, prefix="final_"
    )

    console.print("[bold cyan]\nHierarchy after merging:[/bold cyan]")
    hierarchy_str = str(model.hierarchy)
    console.print(Text.from_ansi(hierarchy_str))
    save_json(
        {"hierarchy": Text.from_ansi(hierarchy_str).plain}, output_dir, "hierarchy.json"
    )

    run_analysis(model, args, output_dir, doc_counts)
    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
