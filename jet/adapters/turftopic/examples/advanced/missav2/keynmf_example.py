from jet.adapters.turftopic.examples.advanced.missav2.cli import (
    add_keynmf_args,
    build_encoder,
    build_keynmf,
    build_parser,
    build_vectorizer,
    start_run,
)
from jet.adapters.turftopic.examples.advanced.missav2.utils import (
    console,
    print_resource_links,
    save_topic_outputs,
)


def parse_args():
    parser = build_parser("KeyNMF Topic Modeling Example", "keynmf_example.py")
    add_keynmf_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir, corpus = start_run(args, __file__)

    model = build_keynmf(args, build_encoder(args), build_vectorizer(args))

    console.print("[bold cyan]Fitting KeyNMF (Nouns Only, No Entities)...[/bold cyan]")
    model.fit_transform(corpus)

    save_topic_outputs(model, corpus, output_dir, top_k=args.top_k)
    print_resource_links(output_dir)


if __name__ == "__main__":
    main()
