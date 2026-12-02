from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    DECOMP_IMPORTANCE,
    add_analysis_args,
    add_plot_args,
    build_encoder,
    build_parser,
    build_vectorizer,
    int_or_auto,
    run_analysis,
    run_plot,
    start_run,
)
from jet.adapters.turftopic.examples.advanced.missav2.utils import (
    console,
    print_resource_links,
    save_topic_outputs,
)
from turftopic import SensTopic


def parse_args():
    parser = build_parser("SensTopic Topic Modeling Example", "senstopic_example.py")

    g = parser.add_argument_group("SensTopic")
    g.add_argument("-n", "--n-components", type=int_or_auto, default="auto",
                   help="Number of topics, or 'auto' (BIC)")  # fmt: skip
    g.add_argument("-s", "--sparsity", type=float, default=1.0,
                   help="L1 penalty: higher = fewer topics per document")  # fmt: skip
    g.add_argument("--max-iter", type=int, default=200, help="Max iterations for S-NMF")
    g.add_argument("--feature-importance", choices=DECOMP_IMPORTANCE, default="combined",
                   help="Word position on axis, angle to axis, or both")  # fmt: skip

    add_plot_args(parser)  # --hover-chars is unused by the decay plot
    add_analysis_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    model = SensTopic(
        n_components=args.n_components,
        encoder=build_encoder(args),
        vectorizer=build_vectorizer(args),
        max_iter=args.max_iter,
        feature_importance=args.feature_importance,
        sparsity=args.sparsity,
        random_state=args.random_state,
    )

    console.print(
        "[bold cyan]Fitting SensTopic (Nouns Only, No Entities)...[/bold cyan]"
    )
    model.fit_transform(corpus)
    console.print(f"Topics used: {model.n_components_}")

    _, doc_counts = save_topic_outputs(model, corpus, output_dir, top_k=args.top_k)

    run_plot(
        args, "Topic Decay Plot", model.plot_topic_decay, output_dir, "topic_decay"
    )
    run_analysis(model, args, output_dir, doc_counts)
    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
