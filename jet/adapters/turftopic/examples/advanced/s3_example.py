# jet_python_modules/jet/adapters/turftopic/examples/advanced/s3_example.py
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import SemanticSignalSeparation

# 1. Initialize Local Encoder
encoder = LlamaCppEncoder()

# 2. Initialize Vectorizer with relaxed settings
# min_df=1 ensures we keep even rare words in our small mock corpus
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# 3. Initialize S3 Model
model = SemanticSignalSeparation(
    n_components=10,
    encoder=encoder,
    vectorizer=vectorizer,  # Pass custom vectorizer
    random_state=42,
)

print("Fitting Semantic Signal Separation...")
model.fit(CORPUS_LG)

print("\nDiscovered Topics:")
# Use top_k=5 to be safe, since some topics might have fewer than 10 significant words
model.print_topics(top_k=5)

# 4. Visualize Concept Compass (Relationship between two topics)
try:
    print("\nGenerating Concept Compass for Topic 0 and 1...")
    fig = model.plot_concept_compass(0, 1)
    # fig.show() # Uncomment to display in browser
except Exception as e:
    print(f"Could not plot compass: {e}")
