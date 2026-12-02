# jet_python_modules/jet/adapters/turftopic/examples/advanced/hierarchy_example.py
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
    n_components=2,
    top_n=10,
    vectorizer=vectorizer,
    encoder=encoder,  # Pass local encoder
    random_state=42,
)
model_keynmf.fit(CORPUS)

print("Root Topics:")
model_keynmf.print_topics()

model_keynmf.hierarchy.divide_children(n_subtopics=3)

print("\nAfter Division:")
print(model_keynmf.hierarchy)

print("\n--- Clustering Bottom-Up Hierarchy ---")
vectorizer_cluster = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")
model_cluster = ClusteringTopicModel(
    n_reduce_to=10,
    vectorizer=vectorizer_cluster,
    encoder=encoder,  # Pass local encoder
    random_state=42,
)
model_cluster.fit_predict(CORPUS)

print("Final Topics:")
model_cluster.print_topics()

print("\nCluster Hierarchy:")
print(model_cluster.hierarchy)
