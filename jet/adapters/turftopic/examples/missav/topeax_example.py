# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/topeax_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
from turftopic import Topeax

encoder = LlamaCppEncoder()

model = Topeax(
    encoder=encoder, vectorizer=entity_free_vectorizer, perplexity=30, random_state=42
)

print("Fitting Topeax (Nouns Only, No Entities)...")
document_topic_matrix = model.fit_transform(corpus)

print(f"\nAutomatically discovered {len(model.components_)} topics.")
print("\nDiscovered Topics:")
model.print_topics(top_k=5)

# Visualize Steps
try:
    print("\nGenerating Step-by-Step Visualization...")
    fig = model.plot_steps()
    # fig.show()
except Exception as e:
    print(f"Could not plot steps: {e}")

# Analyze
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
