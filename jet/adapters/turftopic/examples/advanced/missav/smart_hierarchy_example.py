import argparse
from typing import List

import numpy as np
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.examples.advanced.missav.shared_resources import (
    SharedResources,
)
from jet.adapters.turftopic.examples.advanced.missav.utils import (
    console,
    get_topic_doc_counts,
    save_json,
    setup_output_dir,
)
from rich.table import Table
from rich.text import Text
from turftopic import KeyNMF


def should_divide_node(
    node,
    corpus: List[str],
    current_depth: int,
    max_depth: int,
    min_docs_per_node: int,
    min_topic_strength: float,
) -> bool:
    """
    Determines if a node should be subdivided based on sensible criteria.

    Args:
        node: The TopicNode to evaluate.
        corpus: The full original corpus (used to count docs if not stored in node).
        current_depth: The current depth of the node in the tree.
        max_depth: Maximum allowed hierarchy depth.
        min_docs_per_node: Minimum number of documents required to divide.
        min_topic_strength: Minimum average keyword strength to divide.

    Returns:
        True if the node should be divided, False otherwise.
    """
    # 1. Check Max Depth
    if current_depth >= max_depth:
        return False

    # 2. Check Document Count
    # We estimate doc count by summing the document_topic_vector if available,
    # or by checking the model's internal state if necessary.
    # For KeyNMF, document_topic_vector represents the weight of this topic in all docs.
    if node.document_topic_vector is not None:
        # Approximate number of documents strongly associated with this topic
        # by counting docs where this topic is the dominant one or has significant weight
        n_docs_in_node = np.sum(node.document_topic_vector > 0.1)
    else:
        n_docs_in_node = 0

    if n_docs_in_node < min_docs_per_node:
        return False

    # 3. Check Topic Strength/Coherence (Optional heuristic)
    # If the top words have very low importance, the topic might be noise or too broad/generic
    if node.word_importance is not None:
        top_k_imp = np.sort(node.word_importance)[-10:]  # Top 10 words
        if np.mean(top_k_imp) < min_topic_strength:
            return False

    return True


def smart_divide_node(
    model: KeyNMF,
    node,
    corpus: List[str],
    current_depth: int,
    n_subtopics: int = 3,
    max_depth: int = 4,
    min_docs_per_node: int = 15,
    min_topic_strength: float = 0.05,
):
    """
    Recursively divides a node if it meets the 'should_divide' criteria.
    """
    if not should_divide_node(
        node, corpus, current_depth, max_depth, min_docs_per_node, min_topic_strength
    ):
        return

    console.print(
        f"[dim]Dividing node at path {node.path} (Depth: {current_depth}, Docs: ~{np.sum(node.document_topic_vector > 0.1)})[/dim]"
    )

    try:
        # Perform the division
        node.divide(n_subtopics=n_subtopics)

        # Recursively divide children
        if node.children:
            for child in node.children:
                smart_divide_node(
                    model,
                    child,
                    corpus,
                    current_depth + 1,
                    n_subtopics,
                    max_depth,
                    min_docs_per_node,
                    min_topic_strength,
                )
    except Exception as e:
        console.print(f"[red]Error dividing node {node.path}: {e}[/red]")


def main(shared_res: SharedResources, args):
    code = args.code
    OUTPUT_DIR = setup_output_dir(__file__, code)

    corpus = shared_res.corpus
    embeddings = shared_res.embeddings
    vectorizer = shared_res.vectorizer

    # Initialize KeyNMF with a small number of root topics
    # We start small and let the smart division expand only where necessary
    n_root_topics = args.n_root_topics

    console.print("[bold cyan]--- Step 1: Fitting Root KeyNMF Model ---[/bold cyan]")
    model = KeyNMF(
        n_components=n_root_topics,
        top_n=15,
        vectorizer=vectorizer,
        encoder=shared_res.encoder,
        random_state=args.random_state,
    )

    model.fit_transform(corpus, embeddings=embeddings)

    console.print("[bold cyan]--- Step 2: Smart Recursive Division ---[/bold cyan]")
    console.print(
        f"Criteria: Min Docs={args.min_docs_per_node}, Max Depth={args.max_depth}, "
        f"Min Strength={args.min_topic_strength}, Subtopics per split={args.n_subtopics}"
    )

    # Start recursion from the root's children
    if model.hierarchy and model.hierarchy.children:
        for child in model.hierarchy.children:
            smart_divide_node(
                model,
                child,
                corpus,
                current_depth=1,
                n_subtopics=args.n_subtopics,
                max_depth=args.max_depth,
                min_docs_per_node=args.min_docs_per_node,
                min_topic_strength=args.min_topic_strength,
            )

    console.print("[bold cyan]--- Step 3: Final Hierarchy Summary ---[/bold cyan]")

    # Print the final tree using the user-specified top_k
    console.print(
        model.hierarchy.print_tree(max_depth=args.max_depth, top_k=args.top_k)
    )

    # Save hierarchy structure
    hierarchy_str = str(model.hierarchy)
    save_json(
        {"hierarchy": Text.from_ansi(hierarchy_str).plain},
        OUTPUT_DIR,
        "smart_hierarchy.json",
    )

    # Collect leaf nodes for analysis
    leaves = model.hierarchy.collect_leaves()
    console.print(
        f"[bold green]Total Leaf Topics Generated: {len(leaves)}[/bold green]"
    )

    # Analyze leaf topics
    leaf_data = []
    doc_counts = get_topic_doc_counts(model, raw_documents=corpus)

    table = Table(title="Leaf Topic Analysis")
    table.add_column("Path", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column(f"Top {args.top_k} Keywords (with Scores)", style="green")

    for leaf in leaves:
        path_str = ".".join(map(str, leaf.path))
        # Use the user-specified top_k here
        words = leaf.get_words(top_k=args.top_k)

        # Format keywords with their scores: word(score)
        keyword_str = ", ".join([f"{w[0]}({w[1]:.3f})" for w in words])

        # Estimate doc count for this specific leaf
        if leaf.document_topic_vector is not None:
            n_docs = np.sum(leaf.document_topic_vector > 0.1)
        else:
            n_docs = 0

        table.add_row(path_str, str(int(n_docs)), keyword_str)

        # Save detailed data including scores
        leaf_data.append(
            {
                "path": path_str,
                "doc_count_approx": int(n_docs),
                "keywords": [{"word": w[0], "score": float(w[1])} for w in words],
            }
        )

    console.print(table)
    save_json(leaf_data, OUTPUT_DIR, "leaf_topics.json")

    # Optional: Analyze with LLM
    console.print("[bold cyan]--- Step 5: LLM Analysis (Optional) ---[/bold cyan]")
    try:
        analyzer = LlamaCppAnalyzer(use_summaries=False)
        analysis = model.analyze_topics(analyzer, use_documents=True)
        console.print(analysis.to_df())
    except Exception as e:
        console.print(f"[yellow]Could not perform LLM analysis: {e}[/yellow]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Smart Hierarchical Topic Modeling Example"
    )
    parser.add_argument("code", type=str, help="Code for fetching corpus data")
    parser.add_argument(
        "--n-root-topics",
        type=int,
        default=3,
        help="Number of root topics to start with (default: 3)",
    )
    parser.add_argument(
        "--n-subtopics",
        type=int,
        default=3,
        help="Number of subtopics to create per division (default: 3)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=4,
        help="Maximum hierarchy depth (default: 4)",
    )
    parser.add_argument(
        "--min-docs-per-node",
        type=int,
        default=15,
        help="Minimum documents required to divide a node (default: 15)",
    )
    parser.add_argument(
        "--min-topic-strength",
        type=float,
        default=0.05,
        help="Minimum average keyword strength to divide (default: 0.05)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top keywords to display per topic (default: 5)",
    )
    parser.add_argument(
        "-r",
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    shared_res = SharedResources(code=args.code)
    main(shared_res, args)
