# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/clustering_recluster_example.py
from hdbscan import HDBSCAN
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
from turftopic import ClusteringTopicModel

encoder = LlamaCppEncoder()

model = ClusteringTopicModel(
    # feature_importance="c-tf-idf",
    feature_importance="centroid",
    vectorizer=entity_free_vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)

print("--- Step 1: Initial Clustering (Nouns Only) ---")
labels = model.fit_predict(corpus)
initial_count = len(model.classes_)
print(f"Initial raw topics found: {initial_count}")
model.print_topics(top_k=5)

print("\n--- Step 2: Reclustering (Merging to 5 topics) ---")
model.reduce_topics(n_reduce_to=5, reduction_method="average", metric="cosine")

final_count = len(model.classes_)
print(f"Final topics after merging: {final_count}")
model.print_topics(top_k=5)

print("\nHierarchy after merging:")
print(model.hierarchy)

# Analyze
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
