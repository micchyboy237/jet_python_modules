# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/s3_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
from turftopic import SemanticSignalSeparation

encoder = LlamaCppEncoder()

model = SemanticSignalSeparation(
    n_components=10, encoder=encoder, vectorizer=entity_free_vectorizer, random_state=42
)

print("Fitting S3 (Nouns Only, No Entities)...")
model.fit(corpus)

print("\nDiscovered Topics:")
model.print_topics(top_k=5, show_negative=True)

# Visualize Concept Compass
try:
    print("\nGenerating Concept Compass...")
    fig = model.plot_concept_compass(0, 1)
    # fig.show()
except Exception as e:
    print(f"Could not plot compass: {e}")

# Analyze
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
