import joblib
import numpy as np
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from jet.adapters.turftopic.vectorizers.entity_free import EntityFreeVectorizer
from rich.console import Console
from rich.table import Table
from turftopic import KeyNMF

console = Console()


def should_divide_node(
    node,
    corpus: list[str],
    current_depth: int,
    max_depth: int,
    min_docs_per_node: int,
    min_topic_strength: float,
) -> bool:
    """
    Determines if a node should be subdivided based on sensible criteria.
    """
    if current_depth >= max_depth:
        return False

    # Estimate number of documents associated with this node
    if node.document_topic_vector is not None:
        # Using a threshold of 0.1 to count significant association
        n_docs_in_node = np.sum(node.document_topic_vector > 0.1)
    else:
        n_docs_in_node = 0

    if n_docs_in_node < min_docs_per_node:
        return False

    # Check topic strength based on top keywords
    if node.word_importance is not None:
        # Get top 10 importances
        top_k_imp = np.sort(node.word_importance)[-10:]
        if len(top_k_imp) > 0 and np.mean(top_k_imp) < min_topic_strength:
            return False

    return True


def smart_divide_node(
    model: KeyNMF,
    node,
    corpus: list[str],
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
        f"[dim]Dividing node at path {node.path} (Depth: {current_depth}, Docs: ~{np.sum(node.document_topic_vector > 0.1) if node.document_topic_vector is not None else 0})[/dim]"
    )

    try:
        node.divide(n_subtopics=n_subtopics)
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


def main():
    # Configuration
    N_ROOT_TOPICS = 5
    N_SUBTOPICS = 3
    MAX_DEPTH = 3
    MIN_DOCS_PER_NODE = 10
    MIN_TOPIC_STRENGTH = 0.05
    TOP_K = 5
    RANDOM_STATE = 42

    console.print("[bold cyan]--- Step 1: Setup Encoder and Vectorizer ---[/bold cyan]")
    encoder = LlamaCppEncoder()
    # EntityFreeVectorizer is good for CORPUS_LG_ENTS as it handles entities intelligently
    vectorizer = EntityFreeVectorizer(
        nlp="en_core_web_sm",
        min_df=2,
        max_df=0.95,
        exclude_ent_types={
            "PERSON",
            "DATE",
            "TIME",
            "PERCENT",
            "MONEY",
            "QUANTITY",
            "ORDINAL",
            "CARDINAL",
        },
    )

    console.print("[bold cyan]--- Step 2: Fitting Root KeyNMF Model ---[/bold cyan]")
    model = KeyNMF(
        n_components=N_ROOT_TOPICS,
        top_n=15,
        vectorizer=vectorizer,
        encoder=encoder,
        random_state=RANDOM_STATE,
    )

    # Fit the model
    document_topic_matrix = model.fit_transform(CORPUS_LG_ENTS)

    # Fix: Use components_ shape instead of classes_ which may not exist
    n_topics = model.components_.shape[0]
    console.print(f"[green]Root model fitted with {n_topics} topics.[/green]")

    console.print("[bold cyan]--- Step 3: Smart Recursive Division ---[/bold cyan]")
    console.print(
        f"Criteria: Min Docs={MIN_DOCS_PER_NODE}, Max Depth={MAX_DEPTH}, "
        f"Min Strength={MIN_TOPIC_STRENGTH}, Subtopics per split={N_SUBTOPICS}"
    )

    if model.hierarchy and model.hierarchy.children:
        for child in model.hierarchy.children:
            smart_divide_node(
                model,
                child,
                CORPUS_LG_ENTS,
                current_depth=1,
                n_subtopics=N_SUBTOPICS,
                max_depth=MAX_DEPTH,
                min_docs_per_node=MIN_DOCS_PER_NODE,
                min_topic_strength=MIN_TOPIC_STRENGTH,
            )

    console.print("[bold cyan]--- Step 4: Final Hierarchy Summary ---[/bold cyan]")
    console.print(model.hierarchy.print_tree(max_depth=MAX_DEPTH, top_k=TOP_K))

    leaves = model.hierarchy.collect_leaves()
    console.print(
        f"[bold green]Total Leaf Topics Generated: {len(leaves)}[/bold green]"
    )

    # Display Leaf Analysis Table
    table = Table(title="Leaf Topic Analysis")
    table.add_column("Path", style="cyan")
    table.add_column("Doc Count", justify="center", style="magenta")
    table.add_column(f"Top {TOP_K} Keywords", style="green")

    leaf_data = []
    for leaf in leaves:
        path_str = ".".join(map(str, leaf.path))
        words = leaf.get_words(top_k=TOP_K)
        keyword_str = ", ".join([f"{w[0]}({w[1]:.3f})" for w in words])

        if leaf.document_topic_vector is not None:
            n_docs = int(np.sum(leaf.document_topic_vector > 0.1))
        else:
            n_docs = 0

        table.add_row(path_str, str(n_docs), keyword_str)
        leaf_data.append(
            {
                "path": path_str,
                "doc_count": n_docs,
                "keywords": [{"word": w[0], "score": float(w[1])} for w in words],
            }
        )

    console.print(table)

    # Optional: Analyze with LLM
    console.print("[bold cyan]--- Step 5: LLM Analysis (Optional) ---[/bold cyan]")
    try:
        analyzer = LlamaCppAnalyzer(use_summaries=False)
        analysis = model.analyze_topics(analyzer, use_documents=True)
        console.print(analysis.to_df())
    except Exception as e:
        console.print(f"[yellow]Could not perform LLM analysis: {e}[/yellow]")

    # Save Model
    output_path = "smart_hierarchy_model.joblib"
    joblib.dump(model, output_path)
    console.print(f"[bold blue]Model saved to:[/bold blue] {output_path}")


if __name__ == "__main__":
    main()
