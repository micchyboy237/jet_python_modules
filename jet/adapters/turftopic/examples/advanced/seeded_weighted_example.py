from jet.adapters.turftopic.embed import LlamaCppEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from turftopic import KeyNMF

# 1. Create Sample Input Objects with Title and Details
CORPUS_TITLE_DETAILS = [
    {
        "title": "AI Revolution",
        "details": "New large language models are revolutionizing software development and automating coding tasks.",
    },
    {
        "title": "Market Crash",
        "details": "Global stock markets fell sharply today due to persistent inflation fears and poor tech earnings reports.",
    },
    {
        "title": "Green Energy",
        "details": "Solar panel efficiency has reached record levels, making renewable energy more cost-effective than fossil fuels.",
    },
    {
        "title": "Space Exploration",
        "details": "NASA and private companies are accelerating missions to Mars, focusing on sustainable colonization technologies.",
    },
    {
        "title": "Remote Work",
        "details": "The pandemic has permanently shifted remote work trends, leading to a surge in demand for cloud computing services.",
    },
    {
        "title": "Crypto Regulation",
        "details": "Lawmakers are debating new cryptocurrency regulations aimed at protecting investors and preventing money laundering.",
    },
    {
        "title": "Healthcare AI",
        "details": "Artificial intelligence is increasingly being used in healthcare diagnostics, improving patient care and early detection.",
    },
    {
        "title": "Electric Vehicles",
        "details": "Major automotive manufacturers released new electric vehicle models with significantly better battery life and range.",
    },
]

titles = [item["title"] for item in CORPUS_TITLE_DETAILS]
details = [item["details"] for item in CORPUS_TITLE_DETAILS]
corpus_text = [f"{t} {d}" for t, d in zip(titles, details)]

encoder = LlamaCppEncoder()
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 2. Encode Titles and Details Separately
print("Encoding titles and details...")
title_embeddings = encoder.encode(titles)
detail_embeddings = encoder.encode(details)

# 3. Create Weighted Composite Embeddings
# Give title a higher weight (e.g., 0.8) and details a lower weight (e.g., 0.2)
title_weight = 0.8
detail_weight = 0.2

composite_embeddings = (title_weight * title_embeddings) + (
    detail_weight * detail_embeddings
)

# Normalize the composite embeddings (crucial for cosine similarity based models)
composite_embeddings = normalize(composite_embeddings)

# 4. Fit KeyNMF with Pre-computed Weighted Embeddings AND a Seed Phrase
print("Fitting KeyNMF with weighted embeddings AND seed phrase 'Technology'...")
model_weighted_seeded = KeyNMF(
    n_components=4,
    top_n=5,
    encoder=encoder,
    vectorizer=vectorizer,
    seed_phrase="Technology and Innovation",  # <--- Added Seed
    seed_exponent=2.0,  # <--- Added Exponent
    random_state=42,
)

# Pass the composite embeddings explicitly
document_topic_matrix = model_weighted_seeded.fit_transform(
    corpus_text, embeddings=composite_embeddings
)

print("\nDiscovered Topics (Weighted Titles + Seeded):")
model_weighted_seeded.print_topics()

# 5. Compare with Unweighted, Unseeded Approach
print("\n--- Comparison: Standard Unweighted & Unseeded Approach ---")
standard_embeddings = encoder.encode(corpus_text)
model_standard = KeyNMF(
    n_components=4,
    top_n=5,
    encoder=encoder,
    vectorizer=vectorizer,
    random_state=42,
)
model_standard.fit_transform(corpus_text, embeddings=standard_embeddings)
print("Standard Topics:")
model_standard.print_topics()

print("\n--- Key Takeaway ---")
print("The 'Weighted + Seeded' model focuses heavily on Tech/AI topics because:")
print("1. The Title weight ensures 'AI Revolution' dominates its document vector.")
print(
    "2. The Seed Phrase penalizes non-tech topics like 'Market Crash' or 'Crypto Regulation'."
)
