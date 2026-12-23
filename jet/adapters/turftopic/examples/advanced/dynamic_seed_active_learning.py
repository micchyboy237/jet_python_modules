import numpy as np
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from scipy.stats import entropy
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import KeyNMF


def active_learning_seed_selection(corpus, initial_seed, encoder, n_rounds=2):
    """
    Uses active learning to select uncertain documents and update the seed.
    """
    current_seed = initial_seed
    vectorizer = CountVectorizer(min_df=1, max_df=0.95, stop_words="english")

    for i in range(n_rounds):
        print(f"\n--- Active Learning Round {i + 1} with Seed: '{current_seed}' ---")

        # 1. Fit Model
        model = KeyNMF(
            n_components=4,
            top_n=10,
            encoder=encoder,
            vectorizer=vectorizer,
            seed_phrase=current_seed,
            seed_exponent=2.0,
            random_state=42,
        )
        doc_topic_matrix = model.fit_transform(corpus)

        # 2. Calculate Entropy for each document
        # High entropy means the document is equally distributed across topics (uncertain)
        entropies = np.apply_along_axis(entropy, 1, doc_topic_matrix)

        # 3. Select the most uncertain document
        most_uncertain_idx = np.argmax(entropies)
        uncertain_doc = corpus[most_uncertain_idx]

        print(f"Most Uncertain Document: '{uncertain_doc[:100]}...'")

        # 4. Update Seed based on the uncertain document
        # In a real system, you might ask an LLM to summarize this doc into a seed
        # Here, we simply use the document itself as the new seed phrase
        current_seed = uncertain_doc

        print(f"New Seed Phrase: '{current_seed[:100]}...'")

        print("\nCurrent Topics:")
        model.print_topics(top_k=5)

    return model


if __name__ == "__main__":
    encoder = LlamaCppEncoder()

    final_model = active_learning_seed_selection(
        corpus=CORPUS_LG, initial_seed="Science", encoder=encoder, n_rounds=2
    )

    print("\n--- Final Active Learning Topics ---")
    final_model.print_topics()
