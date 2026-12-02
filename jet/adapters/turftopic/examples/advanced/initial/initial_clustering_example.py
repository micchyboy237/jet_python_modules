# jet_python_modules/jet/adapters/turftopic/examples/advanced/clustering_example.py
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
model = ClusteringTopicModel(
    n_reduce_to=15,
    feature_importance="c-tf-idf",
    reduction_method="average",
    reduction_distance_metric="cosine",
    vectorizer=vectorizer,
    encoder=encoder,  # Pass the local encoder
    random_state=42,
)

print("Fitting Clustering Model with local embeddings...")
labels = model.fit_predict(CORPUS)

print("\nDiscovered Topics (Reduced to 15):")
model.print_topics()

print("\nTopic Hierarchy:")
print(model.hierarchy)

# 4. Analyze with Local LLM
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
