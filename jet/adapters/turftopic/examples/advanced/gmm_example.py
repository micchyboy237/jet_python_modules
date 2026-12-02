# jet_python_modules/jet/adapters/turftopic/examples/advanced/gmm_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import GMM

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize Dimensionality Reduction (Recommended for GMM)
pca = PCA(n_components=10, random_state=42)

# 3. Initialize Vectorizer with relaxed settings
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 4. Initialize GMM Model
model = GMM(
    n_components=10,
    encoder=encoder,
    vectorizer=vectorizer,  # Pass custom vectorizer
    dimensionality_reduction=pca,
    weight_prior="dirichlet",
    feature_importance="c-tf-idf",
    random_state=42,
)

print("Fitting GMM...")
document_topic_matrix = model.fit_transform(CORPUS_LG)

print("\nDiscovered Topics:")
# Use top_k=5 to be safe
model.print_topics(top_k=5)

# 5. Visualize Density
try:
    print("\nGenerating Density Plot...")
    fig = model.plot_density(show_points=True)
    # fig.show() # Uncomment to display in browser
except Exception as e:
    print(f"Could not plot density: {e}")

# 6. Analyze with Local LLM
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
