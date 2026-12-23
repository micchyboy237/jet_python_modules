from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import KeyNMF

encoder = LlamaCppEncoder()

# Use a broader seed phrase that matches the diverse CORPUS_LG (Tech, Finance, Sports, etc.)
seed_phrase = "Technology and Innovation"

# Using a custom vectorizer can help ensure clean vocabulary,
# but the main fix is the seed phrase and exponent.
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

model = KeyNMF(
    n_components=5,
    top_n=10,
    encoder=encoder,
    vectorizer=vectorizer,
    seed_phrase=seed_phrase,
    seed_exponent=2.0,  # Start with moderate exponent
    random_state=42,
)

print(f"Fitting KeyNMF with seed phrase: '{seed_phrase}'...")
try:
    document_topic_matrix = model.fit_transform(CORPUS_LG)

    print("\nDiscovered Topics (Focused on Tech/Innovation):")
    model.print_topics(top_k=5)

    print("\nTopic Hierarchy:")
    print(model.hierarchy)
except Exception as e:
    print(f"Error during fitting: {e}")
    print("Tip: Try a broader seed phrase or lower seed_exponent (e.g., 1.0).")
