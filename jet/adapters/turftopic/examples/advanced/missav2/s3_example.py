from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    DECOMP_IMPORTANCE,
    add_analysis_args,
    add_plot_args,
    build_encoder,
    build_parser,
    build_vectorizer,
    run_analysis,
    run_plot,
    start_run,
)
from jet.adapters.turftopic.examples.advanced.missav2.utils import (
    console,
    print_resource_links,
    save_topic_outputs,
)
from sklearn.decomposition import PCA
from turftopic import SemanticSignalSeparation


def parse_args():
    parser = build_parser("S3 Topic Modeling Example", "s3_example.py")

    g = parser.add_argument_group("S3")
    g.add_argument(
        "-n", "--n-components", type=int, default=10, help="Number of topics"
    )
    g.add_argument("--decomposition", choices=["fastica", "pca"], default="fastica",
                   help="Decomposition method")  # fmt: skip
    g.add_argument("--max-iter", type=int, default=200,
                   help="Max iterations for ICA (ignored by pca)")  # fmt: skip
    g.add_argument("--feature-importance", choices=DECOMP_IMPORTANCE, default="combined",
                   help="Word position on axis, angle to axis, or both")  # fmt: skip

    add_plot_args(parser)
    g = parser.add_argument_group("concept compass")
    g.add_argument(
        "--compass-x", type=int, default=0, help="Topic index for the X axis"
    )
    g.add_argument(
        "--compass-y", type=int, default=1, help="Topic index for the Y axis"
    )
    add_analysis_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    model = SemanticSignalSeparation(
        n_components=args.n_components,
        encoder=build_encoder(args),
        vectorizer=build_vectorizer(args),
        decomposition=(
            PCA(n_components=args.n_components, random_state=args.random_state)
            if args.decomposition == "pca"
            else None  # None = Turftopic builds FastICA with max_iter
        ),
        max_iter=args.max_iter,
        feature_importance=args.feature_importance,
        random_state=args.random_state,
    )

    console.print("[bold cyan]Fitting S3 (Nouns Only, No Entities)...[/bold cyan]")
    model.fit(corpus)

    _, doc_counts = save_topic_outputs(model, corpus, output_dir, top_k=args.top_k)

    console.print("[bold cyan]\nDiscovered Topics (with negatives):[/bold cyan]")
    model.print_topics(top_k=args.top_k, show_negative=True)

    run_plot(
        args,
        "Concept Compass",
        lambda: model.plot_concept_compass(args.compass_x, args.compass_y),
        output_dir,
        "concept_compass",
    )
    run_analysis(model, args, output_dir, doc_counts)
    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
