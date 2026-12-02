from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    add_clustering_args,
    add_keynmf_args,
    build_cluster_model,
    build_encoder,
    build_keynmf,
    build_parser,
    build_vectorizer,
    start_run,
)
from jet.adapters.turftopic.examples.advanced.missav2.utils import (
    console,
    print_resource_links,
    save_json,
    save_topic_outputs,
)
from rich.text import Text

KEYNMF = "keynmf-"


def parse_args():
    parser = build_parser("Topic Hierarchy Example", "hierarchy_example.py")
    add_keynmf_args(parser, prefix=KEYNMF, n_components=2, top_n=10)
    parser.add_argument_group("hierarchy").add_argument(
        "--n-subtopics", type=int, default=3, help="Subtopics per KeyNMF root topic"
    )
    add_clustering_args(parser, n_reduce_to=5)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    encoder = build_encoder(args)
    vectorizer = build_vectorizer(args)

    # --- Part 1: KeyNMF (top-down) ---
    console.print(
        "[bold cyan]\n--- KeyNMF Top-Down Hierarchy (Nouns Only) ---[/bold cyan]"
    )
    model_keynmf = build_keynmf(args, encoder, vectorizer, prefix=KEYNMF)
    model_keynmf.fit(corpus)
    save_topic_outputs(
        model_keynmf, corpus, output_dir, top_k=args.top_k,
        prefix="keynmf_", save_model=False,
    )  # fmt: skip

    model_keynmf.hierarchy.divide_children(n_subtopics=args.n_subtopics)
    keynmf_hierarchy = str(model_keynmf.hierarchy)
    console.print("[bold cyan]\nAfter Division:[/bold cyan]")
    console.print(Text.from_ansi(keynmf_hierarchy))
    save_json(
        {"keynmf_hierarchy": Text.from_ansi(keynmf_hierarchy).plain},
        output_dir,
        "keynmf_hierarchy.json",
    )

    # --- Part 2: Clustering (bottom-up) ---
    console.print(
        "[bold cyan]\n--- Clustering Bottom-Up Hierarchy (Nouns Only) ---[/bold cyan]"
    )
    model_cluster = build_cluster_model(
        args, encoder, vectorizer, n_reduce_to=args.n_reduce_to
    )
    model_cluster.fit_predict(corpus)

    if len(model_cluster.classes_) > 0:
        save_topic_outputs(
            model_cluster, corpus, output_dir, top_k=args.top_k,
            prefix="clustering_", save_model=False,
        )  # fmt: skip
        clustering_hierarchy = str(model_cluster.hierarchy)
        console.print("[bold cyan]\nCluster Hierarchy:[/bold cyan]")
        console.print(Text.from_ansi(clustering_hierarchy))
        save_json(
            {"clustering_hierarchy": Text.from_ansi(clustering_hierarchy).plain},
            output_dir,
            "clustering_hierarchy.json",
        )
    else:
        console.print("[yellow]No clusters found.[/yellow]")

    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
