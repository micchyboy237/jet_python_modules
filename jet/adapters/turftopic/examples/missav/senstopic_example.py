# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/senstopic_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.missav.config import corpus, entity_free_vectorizer
from turftopic import SensTopic

encoder = LlamaCppEncoder()

model = SensTopic(
    n_components="auto",
    encoder=encoder,
    vectorizer=entity_free_vectorizer,
    sparsity=1.0,
    random_state=42,
)

print("Fitting SensTopic (Nouns Only, No Entities)...")
document_topic_matrix = model.fit_transform(corpus)

print(f"\nAutomatically discovered {len(model.components_)} topics.")
print("\nDiscovered Topics:")
model.print_topics(top_k=5)

try:
    print("\nGenerating Topic Decay Plot...")
    model.plot_topic_decay()
except Exception as e:
    print(f"Could not plot decay: {e}")

print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
