# jet_python_modules/jet/adapters/turftopic/examples/advanced/senstopic_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import SensTopic

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize Vectorizer with relaxed settings
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 3. Initialize SensTopic Model
model = SensTopic(
    n_components=10,
    encoder=encoder,
    vectorizer=vectorizer,  # Pass custom vectorizer
    sparsity=1.0,
    random_state=42,
)

print("Fitting SensTopic...")
document_topic_matrix = model.fit_transform(CORPUS_LG)

print("\nDiscovered Topics:")
model.print_topics(top_k=5)

# 4. Plot Topic Decay (How many topics per document?)
try:
    print("\nGenerating Topic Decay Plot...")
    model.plot_topic_decay()
except Exception as e:
    print(f"Could not plot decay: {e}")

# 5. Analyze with Local LLM
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
