import argparse

from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    LEXICAL_IMPORTANCE,
    add_analysis_args,
    add_plot_args,
    build_encoder,
    build_hover_text,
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
from sklearn.decomposition import PCA
from turftopic import GMM


def parse_args():
    parser = build_parser("GMM Topic Modeling Example", "gmm_example.py")

    g = parser.add_argument_group("GMM")
    g.add_argument("-n", "--n-components", type=int_or_auto, default=10,
                   help="Number of topics, or 'auto' (BIC, needs --weight-prior none)")  # fmt: skip
    g.add_argument("--weight-prior", choices=["dirichlet", "dirichlet_process", "none"],
                   default="dirichlet", help="Prior on component weights")  # fmt: skip
    g.add_argument("--gamma", type=float, default=None,
                   help="Prior concentration (default: 1/n_components)")  # fmt: skip
    g.add_argument("--feature-importance", choices=LEXICAL_IMPORTANCE, default="c-tf-idf",
                   help="Term importance method (lexical only)")  # fmt: skip
    g.add_argument("--pca-components", type=int, default=10,
                   help="PCA dimensions before GMM (0 = no PCA, density plot then fails)")  # fmt: skip

    add_plot_args(parser)
    d = parser.add_argument_group("density plot")
    d.add_argument("--show-points", action=argparse.BooleanOptionalAction, default=True,
                   help="Draw document points")  # fmt: skip
    d.add_argument("--show-keywords", action=argparse.BooleanOptionalAction, default=True,
                   help="Draw topic keywords")  # fmt: skip
    d.add_argument("--light-mode", action=argparse.BooleanOptionalAction, default=False,
                   help="Light colour scale")  # fmt: skip
    add_analysis_args(parser)

    args = parser.parse_args()
    if args.n_components == "auto" and args.weight_prior != "none":
        parser.error("--n-components auto needs --weight-prior none")
    return args


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    model = GMM(
        n_components=args.n_components,
        encoder=build_encoder(args),
        vectorizer=build_vectorizer(args),
        dimensionality_reduction=(
            PCA(n_components=args.pca_components, random_state=args.random_state)
            if args.pca_components > 0
            else None
        ),
        weight_prior=None if args.weight_prior == "none" else args.weight_prior,
        gamma=args.gamma,
        feature_importance=args.feature_importance,
        random_state=args.random_state,
    )

    console.print("[bold cyan]Fitting GMM (Nouns Only, No Entities)...[/bold cyan]")
    model.fit_transform(corpus)

    _, doc_counts = save_topic_outputs(model, corpus, output_dir, top_k=args.top_k)

    run_plot(
        args,
        "Density Plot",
        lambda: model.plot_density(
            hover_text=build_hover_text(corpus, args.hover_chars),
            show_keywords=args.show_keywords,
            show_points=args.show_points,
            light_mode=args.light_mode,
        ),
        output_dir,
        "density_plot",
    )
    run_analysis(model, args, output_dir, doc_counts)
    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
