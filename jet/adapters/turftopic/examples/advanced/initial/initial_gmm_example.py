# jet_python_modules/jet/adapters/turftopic/examples/advanced/gmm_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.decomposition import PCA
from turftopic import GMM

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize Dimensionality Reduction (Recommended for GMM)
# PCA helps make the data more Gaussian-like
pca = PCA(n_components=10, random_state=42)

# 3. Initialize GMM Model
model = GMM(
    n_components=10,
    encoder=encoder,
    dimensionality_reduction=pca,
    weight_prior="dirichlet",  # Use Dirichlet prior for sparser topics
    feature_importance="c-tf-idf",
    random_state=42,
)

print("Fitting GMM...")
document_topic_matrix = model.fit_transform(CORPUS_LG)

print("\nDiscovered Topics:")
model.print_topics()

# 4. Visualize Density
try:
    print("\nGenerating Density Plot...")
    fig = model.plot_density(show_points=True)
    # fig.show() # Uncomment to display in browser
except Exception as e:
    print(f"Could not plot density: {e}")

# 5. Analyze with Local LLM
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
