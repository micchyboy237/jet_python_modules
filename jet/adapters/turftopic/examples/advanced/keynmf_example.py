# jet_python_modules/jet/adapters/turftopic/examples/advanced/keynmf_example.py
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS
from turftopic import KeyNMF
from turftopic.vectorizers.spacy import LemmaCountVectorizer

# 1. Initialize Local Encoder (llama.cpp)
# Uses nomic-embed or whatever is set in your config
encoder = LlamaCppEncoder()

# 2. Initialize Vectorizer
vectorizer = LemmaCountVectorizer("en_core_web_sm", min_df=2, max_df=0.95)

# 3. Initialize KeyNMF with Local Encoder
model = KeyNMF(
    n_components=10,
    top_n=10,
    vectorizer=vectorizer,
    encoder=encoder,  # Pass the local encoder
    random_state=42,
)

# 4. Fit and Transform
print("Fitting KeyNMF with local embeddings...")
document_topic_matrix = model.fit_transform(CORPUS)

print("\nInitial Topics:")
model.print_topics()

print("\nDividing Topic 0 into subtopics...")
model.hierarchy[0].divide(n_subtopics=3)
print(model.hierarchy)

# 5. Analyze with Local LLM
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=True)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
