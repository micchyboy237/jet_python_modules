# jet_python_modules/jet/adapters/turftopic/examples/advanced/senstopic_example.py
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from turftopic import SensTopic

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize SensTopic Model
# Using sparsity=1.0 for a balance between decomposition and clustering
model = SensTopic(n_components=10, encoder=encoder, sparsity=1.0, random_state=42)

print("Fitting SensTopic...")
document_topic_matrix = model.fit_transform(CORPUS_LG)

print("\nDiscovered Topics:")
model.print_topics(top_k=10)

# 3. Plot Topic Decay (How many topics per document?)
try:
    print("\nGenerating Topic Decay Plot...")
    model.plot_topic_decay()
except Exception as e:
    print(f"Could not plot decay: {e}")

# 4. Analyze with Local LLM
from jet.adapters.turftopic.chat import LlamaCppAnalyzer

analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print("\nLLM Analysis:")
print(analysis.to_df())
