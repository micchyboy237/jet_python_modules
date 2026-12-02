# jet_python_modules/jet/adapters/turftopic/examples/advanced/hierarchy_example.py
from hdbscan import HDBSCAN
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import ClusteringTopicModel, KeyNMF
from turftopic.vectorizers.spacy import LemmaCountVectorizer

# Initialize Local Encoder once
encoder = LlamaCppEncoder()

print("--- KeyNMF Top-Down Hierarchy ---")
vectorizer = LemmaCountVectorizer("en_core_web_sm", min_df=2)
model_keynmf = KeyNMF(
    n_components=2, top_n=10, vectorizer=vectorizer, encoder=encoder, random_state=42
)
model_keynmf.fit(CORPUS)

print("Root Topics:")
model_keynmf.print_topics()

model_keynmf.hierarchy.divide_children(n_subtopics=3)

print("\nAfter Division:")
print(model_keynmf.hierarchy)

print("\n--- Clustering Bottom-Up Hierarchy ---")
vectorizer_cluster = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")
# Lower min_cluster_size for small mock corpus
model_cluster = ClusteringTopicModel(
    n_reduce_to=5,
    vectorizer=vectorizer_cluster,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)
model_cluster.fit_predict(CORPUS)

if len(model_cluster.classes_) > 0:
    print("Final Topics:")
    model_cluster.print_topics()

    print("\nCluster Hierarchy:")
    print(model_cluster.hierarchy)
else:
    print("No clusters found for hierarchy demonstration.")
