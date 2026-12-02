# jet_python_modules/jet/adapters/turftopic/examples/advanced/clustering_example.py
from hdbscan import HDBSCAN
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import ClusteringTopicModel

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize Vectorizer (Lower min_df for small mock corpus)
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 3. Initialize Clustering Model with Local Encoder
# Note: We lower min_cluster_size to 2 because our mock corpus is very small (30 docs).
# In production, you would use the default (10-15) or higher.
model = ClusteringTopicModel(
    n_reduce_to=5,  # Reduced target since corpus is small
    feature_importance="c-tf-idf",
    reduction_method="average",
    reduction_distance_metric="cosine",
    vectorizer=vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)

print("Fitting Clustering Model with local embeddings...")
labels = model.fit_predict(CORPUS)

print("\nDiscovered Topics:")
model.print_topics()

print("\nTopic Hierarchy:")
print(model.hierarchy)

# 4. Analyze with Local LLM
if len(model.classes_) > 0:
    print("\nAnalyzing topics with local LLM...")
    analyzer = LlamaCppAnalyzer(use_summaries=False)
    analysis = model.analyze_topics(analyzer, use_documents=True)
    print(analysis.to_df())
else:
    print(
        "\nNo clusters found. Try increasing the corpus size or lowering min_cluster_size further."
    )
