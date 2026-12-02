# jet_python_modules/jet/adapters/turftopic/examples/advanced/topeax_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import Topeax

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize Vectorizer with relaxed settings
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 3. Initialize Topeax Model
model = Topeax(
    encoder=encoder,
    vectorizer=vectorizer,  # Pass custom vectorizer
    perplexity=30,
    random_state=42,
)

print("Fitting Topeax...")
document_topic_matrix = model.fit_transform(CORPUS_LG)

print(f"\nAutomatically discovered {len(model.components_)} topics.")
print("\nDiscovered Topics:")
# Use top_k=5 to be safe
model.print_topics(top_k=5)

# 4. Visualize the Steps (Density Peaks -> GMM)
try:
    print("\nGenerating Step-by-Step Visualization...")
    fig = model.plot_steps()
    # fig.show() # Uncomment to display in browser
except Exception as e:
    print(f"Could not plot steps: {e}")

# 5. Analyze with Local LLM
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
