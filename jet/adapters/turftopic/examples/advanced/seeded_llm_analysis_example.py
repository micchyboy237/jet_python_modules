from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import KeyNMF

encoder = LlamaCppEncoder()
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# Seed phrase for a specific research question
seed_phrase = "Global Economic Trends"

model = KeyNMF(
    n_components=8,
    top_n=10,
    encoder=encoder,
    vectorizer=vectorizer,
    seed_phrase=seed_phrase,
    seed_exponent=2.5,  # Moderate exponent
    random_state=42,
)

print(f"Fitting Seeded KeyNMF for: '{seed_phrase}'...")
try:
    document_topic_matrix = model.fit_transform(CORPUS_LG)

    print("\nInitial Keyword-Based Topics:")
    model.print_topics(top_k=5)

    print("\nAnalyzing and Naming Topics with Local LLM...")
    analyzer = LlamaCppAnalyzer(use_summaries=False)
    analysis = model.analyze_topics(analyzer, use_documents=True)

    print("\nNamed Topics:")
    print(analysis.to_df())

    print("\nRepresentative Documents for Top Named Topic:")
    if analysis.topic_names:
        # Find the original topic ID corresponding to the first named topic
        # Note: analyze_topics updates model.topic_names_ in place
        model.print_representative_documents(
            0, CORPUS_LG, document_topic_matrix, top_k=3
        )
except Exception as e:
    print(f"Error during fitting or analysis: {e}")
    print("Try using a broader seed phrase or lowering the seed_exponent.")
