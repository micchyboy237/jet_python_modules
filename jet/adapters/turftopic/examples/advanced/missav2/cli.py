"""Shared CLI arguments, builders and run helpers for the missav examples."""

import argparse
from typing import Callable

from hdbscan import HDBSCAN
from jet.adapters.llama_cpp.config import EMBED_MODEL, LLM_MODEL
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.missav2.data import get_corpus
from jet.adapters.turftopic.examples.advanced.missav2.utils import (
    analyze_with_llm,
    console,
    save_json,
    save_plot,
    setup_output_dir,
)
from jet.adapters.turftopic.vectorizers.entity_free import EntityFreeVectorizer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from turftopic import ClusteringTopicModel, KeyNMF

LEXICAL_IMPORTANCE = ["soft-c-tf-idf", "c-tf-idf", "fighting-words", "npmi"]
CLUSTER_IMPORTANCE = [*LEXICAL_IMPORTANCE, "centroid", "linear"]
DECOMP_IMPORTANCE = ["axial", "angular", "combined"]
LINKAGE_METHODS = [
    "smallest", "single", "complete", "average",
    "weighted", "centroid", "median", "ward",
]  # fmt: skip


class _Formatter(
    argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    """Shows defaults in --help and keeps the epilog layout."""


# --------------------------------------------------------------------------
# Argument types
# --------------------------------------------------------------------------
def int_or_auto(value: str):
    if value == "auto":
        return "auto"
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'auto', got '{value}'"
        )


def int_or_float(value: str):
    """'2' -> 2 (document count), '0.95' -> 0.95 (proportion)."""
    return float(value) if "." in value else int(value)


def _flag(prefix: str, name: str, short: str | None = None) -> list[str]:
    flags = [f"--{prefix}{name}"]
    if short and not prefix:  # short flags only for un-prefixed groups
        flags.insert(0, short)
    return flags


def _dest(prefix: str, name: str) -> str:
    return f"{prefix}{name}".replace("-", "_")


# --------------------------------------------------------------------------
# Argument groups
# --------------------------------------------------------------------------
def build_parser(description: str, example: str) -> argparse.ArgumentParser:
    """Parser with the general, vectorizer and encoder arguments every example needs."""
    parser = argparse.ArgumentParser(
        description=description,
        epilog=f"Examples:\n  python {example} juc\n  python {example} ugss -r 123 --top-k 8",
        formatter_class=_Formatter,
    )
    parser.add_argument(
        "code",
        type=str,
        default="ugss",
        nargs="?",
        help="Code for fetching corpus data",
    )
    general = parser.add_argument_group("general")
    general.add_argument("-r", "--random-state", type=int, default=42,
                         help="Random state for reproducibility")  # fmt: skip
    general.add_argument("--top-k", type=int, default=5,
                         help="Keywords per topic to save and show")  # fmt: skip

    vec = parser.add_argument_group("vectorizer (EntityFreeVectorizer)")
    vec.add_argument(
        "--spacy-model", default="en_core_web_sm", help="SpaCy pipeline name"
    )
    vec.add_argument("--min-df", type=int_or_float, default=2,
                     help="Min document frequency (int = count, 0.1 = proportion)")  # fmt: skip
    vec.add_argument("--max-df", type=int_or_float, default=0.95,
                     help="Max document frequency (int = count, 0.95 = proportion)")  # fmt: skip

    enc = parser.add_argument_group("encoder (LlamaCppEncoder)")
    enc.add_argument("--embed-model", default=EMBED_MODEL, help="Embedding model name")
    enc.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    return parser


def add_analysis_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("LLM analysis (LlamaCppAnalyzer)")
    g.add_argument("--analyze", action=argparse.BooleanOptionalAction, default=True,
                   help="Name/describe topics with the local LLM")  # fmt: skip
    g.add_argument("--llm-model", default=LLM_MODEL, help="LLM model name")
    g.add_argument("--use-summaries", action=argparse.BooleanOptionalAction, default=False,
                   help="Let the analyzer summarize documents first")  # fmt: skip
    g.add_argument("--use-documents", action=argparse.BooleanOptionalAction, default=True,
                   help="Give top documents to the analyzer")  # fmt: skip


def add_plot_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("plot")
    g.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True,
                   help="Generate and save the plot")  # fmt: skip
    g.add_argument("--hover-chars", type=int, default=0,
                   help="Characters of each document shown on hover (0 = off)")  # fmt: skip


def add_keynmf_args(
    parser: argparse.ArgumentParser,
    prefix: str = "",
    n_components: int = 10,
    top_n: int = 10,
) -> None:
    """KeyNMF arguments. Use prefix='keynmf-' when other models share the parser."""
    g = parser.add_argument_group("KeyNMF" + (" (hierarchy)" if prefix else ""))
    g.add_argument(*_flag(prefix, "n-components", "-n"), type=int_or_auto,
                   default=n_components, help="Number of topics, or 'auto' (BIC)")  # fmt: skip
    g.add_argument(*_flag(prefix, "top-n", "-t"), type=int, default=top_n,
                   help="Keywords extracted per document")  # fmt: skip
    g.add_argument(f"--{prefix}metric", choices=["cosine", "dot"], default="cosine",
                   help="Similarity metric for keyword extraction")  # fmt: skip
    g.add_argument(f"--{prefix}seed-phrase", default=None,
                   help="Free-text aspect of the corpus to explore")  # fmt: skip
    g.add_argument(f"--{prefix}seed-exponent", type=float, default=2.0,
                   help="Exponent applied to document weight for the seed phrase")  # fmt: skip
    g.add_argument(f"--{prefix}cross-lingual", action=argparse.BooleanOptionalAction,
                   default=False, help="Match terms across languages")  # fmt: skip
    g.add_argument(f"--{prefix}term-match-threshold", type=float, default=0.9,
                   help="Cosine threshold for cross-lingual term matching")  # fmt: skip


def add_clustering_args(parser: argparse.ArgumentParser, n_reduce_to: int = 5) -> None:
    g = parser.add_argument_group("clustering model")
    g.add_argument("--feature-importance", choices=CLUSTER_IMPORTANCE, default="centroid",
                   help="Term importance method")  # fmt: skip
    g.add_argument("--dim-reduction", choices=["tsne", "pca", "umap"], default="tsne",
                   help="Dimensionality reduction before clustering (umap needs umap-learn)")  # fmt: skip
    g.add_argument("--dim-components", type=int, default=2,
                   help="Dimensions after reduction")  # fmt: skip
    g.add_argument("--tsne-perplexity", type=float, default=15,
                   help="TSNE perplexity (must be lower than the document count)")  # fmt: skip
    g.add_argument(
        "--min-cluster-size", type=int, default=2, help="HDBSCAN min cluster size"
    )
    g.add_argument("--min-samples", type=int, default=None, help="HDBSCAN min samples")
    g.add_argument(
        "--cluster-metric", default="euclidean", help="HDBSCAN distance metric"
    )
    g.add_argument("--cluster-selection-method", choices=["eom", "leaf"], default="eom",
                   help="HDBSCAN cluster selection method")  # fmt: skip
    g.add_argument("--cluster-selection-epsilon", type=float, default=0.0,
                   help="HDBSCAN cluster selection epsilon")  # fmt: skip
    g.add_argument("--n-reduce-to", type=int, default=n_reduce_to,
                   help="Number of topics after merging")  # fmt: skip
    g.add_argument("--reduction-method", choices=LINKAGE_METHODS, default="average",
                   help="Linkage method for merging topics")  # fmt: skip
    g.add_argument("--reduction-metric", default="cosine",
                   help="Distance metric for merging topics")  # fmt: skip
    g.add_argument("--reduction-representation", choices=["component", "centroid"],
                   default="component", help="Vectors used when merging topics")  # fmt: skip


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def build_encoder(args) -> LlamaCppEncoder:
    return LlamaCppEncoder(model=args.embed_model, batch_size=args.batch_size)


def build_vectorizer(args) -> EntityFreeVectorizer:
    return EntityFreeVectorizer(
        nlp=args.spacy_model, min_df=args.min_df, max_df=args.max_df
    )


def build_hover_text(corpus: list[str], chars: int) -> list[str] | None:
    return [text[:chars] for text in corpus] if chars > 0 else None


def build_keynmf(args, encoder, vectorizer, prefix: str = "") -> KeyNMF:
    get = lambda name: getattr(args, _dest(prefix, name))  # noqa: E731
    return KeyNMF(
        n_components=get("n-components"),
        encoder=encoder,
        vectorizer=vectorizer,
        top_n=get("top-n"),
        random_state=args.random_state,
        metric=get("metric"),
        seed_phrase=get("seed-phrase"),
        seed_exponent=get("seed-exponent"),
        cross_lingual=get("cross-lingual"),
        term_match_threshold=get("term-match-threshold"),
    )


def _build_dim_reduction(args):
    n, seed = args.dim_components, args.random_state
    if args.dim_reduction == "pca":
        return PCA(n_components=n, random_state=seed)
    if args.dim_reduction == "umap":
        from umap import UMAP  # pip install umap-learn

        return UMAP(n_components=n, metric="cosine", random_state=seed)
    return TSNE(
        n_components=n,
        metric="cosine",
        perplexity=args.tsne_perplexity,
        random_state=seed,
    )


def build_cluster_model(
    args, encoder, vectorizer, n_reduce_to: int | None = None
) -> ClusteringTopicModel:
    clustering = HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        metric=args.cluster_metric,
        cluster_selection_method=args.cluster_selection_method,
        cluster_selection_epsilon=args.cluster_selection_epsilon,
    )
    return ClusteringTopicModel(
        encoder=encoder,
        vectorizer=vectorizer,
        dimensionality_reduction=_build_dim_reduction(args),
        clustering=clustering,
        feature_importance=args.feature_importance,
        n_reduce_to=n_reduce_to,
        reduction_method=args.reduction_method,
        reduction_distance_metric=args.reduction_metric,
        reduction_topic_representation=args.reduction_representation,
        random_state=args.random_state,
    )


# --------------------------------------------------------------------------
# Run helpers
# --------------------------------------------------------------------------
def start_run(args, script_path: str):
    """Creates the output dir, saves the arguments and loads the corpus."""
    console.log(f"[dim]Arguments: {vars(args)}[/dim]")
    output_dir = setup_output_dir(script_path, args.code)
    save_json(vars(args), output_dir, "run_args.json")

    console.print("[bold cyan]--- Step 0: Prepare Corpus ---[/bold cyan]")
    corpus = get_corpus(args.code)
    console.log(f"Corpus count: {len(corpus)}")
    if not corpus:
        raise SystemExit(f"No documents found for code '{args.code}'.")
    return output_dir, corpus


def run_plot(args, title: str, make_fig: Callable, output_dir, filename: str) -> None:
    if not args.plot:
        console.log(f"[dim]Skipping {title} (--no-plot).[/dim]")
        return
    console.print(f"[bold cyan]\nGenerating {title}...[/bold cyan]")
    try:
        save_plot(make_fig(), output_dir, filename)
    except Exception as e:
        console.print(f"[red]Could not plot {title}: {e}[/red]")


def run_analysis(model, args, output_dir, doc_counts):
    if not args.analyze:
        console.log("[dim]Skipping LLM analysis (--no-analyze).[/dim]")
        return None
    return analyze_with_llm(
        model,
        output_dir,
        doc_counts,
        llm_model=args.llm_model,
        use_summaries=args.use_summaries,
        use_documents=args.use_documents,
    )
