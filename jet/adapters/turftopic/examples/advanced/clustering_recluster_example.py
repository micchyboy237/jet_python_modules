from hdbscan import HDBSCAN
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import ClusteringTopicModel

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 2. Initialize Model WITHOUT n_reduce_to to see raw clusters
model = ClusteringTopicModel(
    feature_importance="c-tf-idf",
    vectorizer=vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)

print("--- Step 1: Initial Clustering ---")
labels = model.fit_predict(CORPUS_LG)
initial_count = len(model.classes_)
print(f"Initial raw topics found: {initial_count}")
model.print_topics()

# 3. Manual Reclustering (Reduction)
print("\n--- Step 2: Reclustering (Merging to 5 topics) ---")
# This merges similar topics based on cosine similarity of their centroids
model.reduce_topics(n_reduce_to=5, reduction_method="average", metric="cosine")

final_count = len(model.classes_)
print(f"Final topics after merging: {final_count}")
model.print_topics()

print("\nHierarchy after merging:")
print(model.hierarchy)
