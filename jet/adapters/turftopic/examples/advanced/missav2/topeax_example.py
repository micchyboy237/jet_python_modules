from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    add_analysis_args,
    add_plot_args,
    build_encoder,
    build_hover_text,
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
from turftopic import Topeax


def parse_args():
    parser = build_parser("Topeax Topic Modeling Example", "topeax_example.py")

    g = parser.add_argument_group("Topeax")
    g.add_argument("-p", "--perplexity", type=int, default=30,
                   help="TSNE neighbours (Turftopic default is 50)")  # fmt: skip

    add_plot_args(parser)
    g = parser.add_argument_group("plot kind")
    g.add_argument("--plot-kind", choices=["steps", "density", "density3d", "components"],
                   default="steps", help="Which Topeax plot to save")  # fmt: skip
    add_analysis_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    model = Topeax(
        encoder=build_encoder(args),
        vectorizer=build_vectorizer(args),
        perplexity=args.perplexity,
        random_state=args.random_state,
    )

    console.print("[bold cyan]Fitting Topeax (Nouns Only, No Entities)...[/bold cyan]")
    model.fit_transform(corpus)
    console.print(f"Automatically discovered {len(model.components_)} topics.")

    _, doc_counts = save_topic_outputs(model, corpus, output_dir, top_k=args.top_k)

    hover = build_hover_text(corpus, args.hover_chars)
    plots = {
        "steps": lambda: model.plot_steps(hover_text=hover),
        "density": lambda: model.plot_density(hover_text=hover),
        "density3d": lambda: model.plot_density_3d(),
        "components": lambda: model.plot_components(hover_text=hover),
    }
    run_plot(
        args,
        f"{args.plot_kind} plot",
        plots[args.plot_kind],
        output_dir,
        f"topeax_{args.plot_kind}",
    )
    run_analysis(model, args, output_dir, doc_counts)
    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
