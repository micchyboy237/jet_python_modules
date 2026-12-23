from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import KeyNMF

encoder = LlamaCppEncoder()
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# Seed phrase matching a subset of CORPUS_LG (Finance/Economy)
seed_phrase = "Economy and Financial Markets"

print("--- Comparing Seed Exponents ---")

# Model with low exponent (weaker influence of seed)
model_low = KeyNMF(
    n_components=5,
    top_n=10,
    encoder=encoder,
    vectorizer=vectorizer,
    seed_phrase=seed_phrase,
    seed_exponent=1.0,  # Low exponent
    random_state=42,
)
print("\nFitting with seed_exponent=1.0 (Weaker Focus)...")
try:
    model_low.fit_transform(CORPUS_LG)
    print("Topics with Exponent 1.0:")
    model_low.print_topics(top_k=5)
except Exception as e:
    print(f"Failed with exponent 1.0: {e}")

# Model with high exponent (stronger influence of seed)
model_high = KeyNMF(
    n_components=5,
    top_n=10,
    encoder=encoder,
    vectorizer=vectorizer,
    seed_phrase=seed_phrase,
    seed_exponent=3.0,  # Moderate-High exponent
    random_state=42,
)
print("\nFitting with seed_exponent=3.0 (Stronger Focus)...")
try:
    model_high.fit_transform(CORPUS_LG)
    print("Topics with Exponent 3.0:")
    model_high.print_topics(top_k=5)
except Exception as e:
    print(f"Failed with exponent 3.0: {e}")
    print(
        "Note: High exponents can zero out the keyword matrix if few documents match the seed."
    )

print("\nNote: Higher exponents force the model to prioritize documents and keywords ")
print(
    "closely related to the seed phrase, potentially ignoring other strong signals in the data."
)
