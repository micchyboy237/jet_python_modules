from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import KeyNMF

encoder = LlamaCppEncoder()

# Define a robust vectorizer for both models
vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

# --- 1. Unseeded Model (Baseline) ---
print("--- Unseeded Model (Baseline) ---")
model_unseeded = KeyNMF(
    n_components=3,
    top_n=5,
    encoder=encoder,
    vectorizer=vectorizer,  # Use the custom vectorizer here too
    random_state=42,
)
model_unseeded.fit_transform(CORPUS_LG)

print("\nRoot Topics (Unseeded):")
model_unseeded.print_topics()

# Divide the first root topic to see its natural subtopics
if model_unseeded.hierarchy.children:
    first_child = model_unseeded.hierarchy.children[0]
    first_child.divide(n_subtopics=2)
    print("\nHierarchy after dividing first unseeded topic:")
    print(model_unseeded.hierarchy)

# Analyze with LLM
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis_unseeded = model_unseeded.analyze_topics(analyzer, use_documents=True)
print("\nUnseeded Topic Labels:")
print(analysis_unseeded.to_df()[["topic_names", "topic_descriptions"]])


# --- 2. Seeded Model (Focused) ---
print("\n\n--- Seeded Model (Focus: 'Technology and AI') ---")
model_seeded = KeyNMF(
    n_components=3,
    top_n=5,
    encoder=encoder,
    vectorizer=vectorizer,  # Use the same custom vectorizer
    seed_phrase="Technology and Artificial Intelligence",
    seed_exponent=2.5,
    random_state=42,
)
model_seeded.fit_transform(CORPUS_LG)

print("\nRoot Topics (Seeded):")
model_seeded.print_topics()

# Divide the first seeded topic to see its specialized subtopics
if model_seeded.hierarchy.children:
    first_child_seeded = model_seeded.hierarchy.children[0]
    first_child_seeded.divide(n_subtopics=2)
    print("\nHierarchy after dividing first seeded topic:")
    print(model_seeded.hierarchy)

# Analyze with LLM
analysis_seeded = model_seeded.analyze_topics(analyzer, use_documents=True)
print("\nSeeded Topic Labels:")
print(analysis_seeded.to_df()[["topic_names", "topic_descriptions"]])

print("\n--- Summary of Differences ---")
print(
    "1. Hierarchy: The seeded model's hierarchy branches into specific tech/AI subfields,"
)
print(
    "   whereas the unseeded model might branch into general categories like 'Finance' or 'Sports'."
)
print(
    "2. Labels: The seeded model generates labels strictly related to the seed phrase,"
)
print("   providing more focused and relevant descriptions for the research question.")
