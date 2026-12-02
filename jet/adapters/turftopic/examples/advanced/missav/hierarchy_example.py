# jet_python_modules/jet/adapters/turftopic/examples/missav/hierarchy_example.py

from hdbscan import HDBSCAN
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.missav.config import (
    corpus,
    entity_free_vectorizer,
)
from jet.adapters.turftopic.examples.advanced.missav.utils import (
    console,
    get_topic_doc_counts,
    print_resource_links,
    save_json,
    setup_output_dir,
)
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from turftopic import ClusteringTopicModel, KeyNMF

# Setup Output
OUTPUT_DIR = setup_output_dir(__file__)

encoder = LlamaCppEncoder()

console.print("[bold cyan]--- KeyNMF Top-Down Hierarchy (Nouns Only) ---[/bold cyan]")
model_keynmf = KeyNMF(
    n_components=2,
    top_n=10,
    vectorizer=entity_free_vectorizer,
    encoder=encoder,
    random_state=42,
)
model_keynmf.fit(corpus)

console.print("[bold cyan]Root Topics:[/bold cyan]")
model_keynmf.print_topics(top_k=5)

model_keynmf.hierarchy.divide_children(n_subtopics=3)
hierarchy_str = str(model_keynmf.hierarchy)
console.print("[bold cyan]\nAfter Division:[/bold cyan]")
console.print(hierarchy_str)
save_json({"keynmf_hierarchy": hierarchy_str}, OUTPUT_DIR, "keynmf_hierarchy.json")

console.print(
    "[bold cyan]\n--- Clustering Bottom-Up Hierarchy (Nouns Only) ---[/bold cyan]"
)
model_cluster = ClusteringTopicModel(
    n_reduce_to=5,
    vectorizer=entity_free_vectorizer,  # Fixed variable name from config
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)
# Using CORPUS_LG_ENTS as per original logic, but could be 'corpus' if preferred
model_cluster.fit_predict(CORPUS_LG_ENTS)

if len(model_cluster.classes_) > 0:
    console.print("[bold cyan]Final Topics:[/bold cyan]")
    model_cluster.print_topics(top_k=5)

    doc_counts = get_topic_doc_counts(model_cluster)
    topics = model_cluster.get_topics(top_k=5)
    topic_data = [
        {
            "topic_id": t[0],
            "keywords": [w[0] for w in t[1]],
            "doc_count": doc_counts.get(t[0], 0),
        }
        for t in topics
    ]
    save_json(topic_data, OUTPUT_DIR, "clustering_topics.json")

    hierarchy_clust_str = str(model_cluster.hierarchy)
    console.print("[bold cyan]\nCluster Hierarchy:[/bold cyan]")
    console.print(hierarchy_clust_str)
    save_json(
        {"clustering_hierarchy": hierarchy_clust_str},
        OUTPUT_DIR,
        "clustering_hierarchy.json",
    )
else:
    console.print("[yellow]No clusters found.[/yellow]")

print_resource_links(OUTPUT_DIR)
