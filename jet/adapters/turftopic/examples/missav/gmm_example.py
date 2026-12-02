# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/gmm_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
from sklearn.decomposition import PCA
from turftopic import GMM

encoder = LlamaCppEncoder()
pca = PCA(n_components=10, random_state=42)

model = GMM(
    n_components=10,
    encoder=encoder,
    vectorizer=entity_free_vectorizer,
    dimensionality_reduction=pca,
    weight_prior="dirichlet",
    feature_importance="c-tf-idf",
    random_state=42,
)

print("Fitting GMM (Nouns Only, No Entities)...")
document_topic_matrix = model.fit_transform(corpus)

print("\nDiscovered Topics:")
model.print_topics(top_k=5)

# Visualize Density
try:
    print("\nGenerating Density Plot...")
    fig = model.plot_density(show_points=True)
    # fig.show()
except Exception as e:
    print(f"Could not plot density: {e}")

# Analyze
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
