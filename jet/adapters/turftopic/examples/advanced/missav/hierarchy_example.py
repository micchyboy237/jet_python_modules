# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/hierarchy_example.py
from hdbscan import HDBSCAN
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
from turftopic import ClusteringTopicModel, KeyNMF

encoder = LlamaCppEncoder()

print("--- KeyNMF Top-Down Hierarchy (Nouns Only) ---")
model_keynmf = KeyNMF(
    n_components=2,
    top_n=10,
    vectorizer=entity_free_vectorizer,
    encoder=encoder,
    random_state=42,
)
model_keynmf.fit(corpus)

print("Root Topics:")
model_keynmf.print_topics(top_k=5)

model_keynmf.hierarchy.divide_children(n_subtopics=3)
print("\nAfter Division:")
print(model_keynmf.hierarchy)

print("\n--- Clustering Bottom-Up Hierarchy (Nouns Only) ---")
model_cluster = ClusteringTopicModel(
    n_reduce_to=5,
    vectorizer=vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)
model_cluster.fit_predict(CORPUS_LG_ENTS)

if len(model_cluster.classes_) > 0:
    print("Final Topics:")
    model_cluster.print_topics(top_k=5)
    print("\nCluster Hierarchy:")
    print(model_cluster.hierarchy)
else:
    print("No clusters found.")
