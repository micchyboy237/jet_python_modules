# jet_python_modules/jet/adapters/turftopic/examples/missav/clustering_recluster_example.py

from hdbscan import HDBSCAN
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.missav.config import (
    corpus,
    entity_free_vectorizer,
)
from jet.adapters.turftopic.examples.advanced.missav.utils import (
    console,
    get_topic_doc_counts,
    print_resource_links,
    save_df,
    save_json,
    setup_output_dir,
)
from turftopic import ClusteringTopicModel

# Setup Output
OUTPUT_DIR = setup_output_dir(__file__)

encoder = LlamaCppEncoder()
model = ClusteringTopicModel(
    feature_importance="centroid",
    vectorizer=entity_free_vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)

console.print("[bold cyan]--- Step 1: Initial Clustering (Nouns Only) ---[/bold cyan]")
labels = model.fit_predict(corpus)
initial_count = len(model.classes_)
console.print(f"Initial raw topics found: {initial_count}")

# Save Initial Topics
initial_topics = model.get_topics(top_k=5)
doc_counts_initial = get_topic_doc_counts(model)
initial_data = [
    {
        "topic_id": t[0],
        "keywords": [w[0] for w in t[1]],
        "doc_count": doc_counts_initial.get(t[0], 0),
    }
    for t in initial_topics
]
save_json(initial_data, OUTPUT_DIR, "initial_topics.json")
model.print_topics(top_k=5)

console.print(
    "[bold cyan]\n--- Step 2: Reclustering (Merging to 5 topics) ---[/bold cyan]"
)
model.reduce_topics(n_reduce_to=5, reduction_method="average", metric="cosine")
final_count = len(model.classes_)
console.print(f"Final topics after merging: {final_count}")

# Save Final Topics
final_topics = model.get_topics(top_k=5)
doc_counts_final = get_topic_doc_counts(model)
final_data = [
    {
        "topic_id": t[0],
        "keywords": [w[0] for w in t[1]],
        "doc_count": doc_counts_final.get(t[0], 0),
    }
    for t in final_topics
]
save_json(final_data, OUTPUT_DIR, "final_topics.json")
model.print_topics(top_k=5)

console.print("[bold cyan]\nHierarchy after merging:[/bold cyan]")
hierarchy_str = str(model.hierarchy)
console.print(hierarchy_str)
save_json({"hierarchy": hierarchy_str}, OUTPUT_DIR, "hierarchy.json")

console.print("[bold cyan]\nAnalyzing topics with local LLM...[/bold cyan]")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
df_analysis = analysis.to_df()

# Add doc counts to analysis DF
df_analysis["doc_count"] = df_analysis.index.map(lambda x: doc_counts_final.get(x, 0))
save_df(df_analysis, OUTPUT_DIR, "llm_analysis")

console.print(df_analysis)

print_resource_links(OUTPUT_DIR)
