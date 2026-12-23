import numpy as np
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import KeyNMF


def expand_seed_via_cooccurrence(corpus, initial_seed, encoder, n_expansions=2):
    """
    Expands seed phrase by adding high-cooccurrence terms from initial topics.
    """
    current_seed = initial_seed
    vectorizer = CountVectorizer(min_df=2, max_df=0.95, stop_words="english")

    # Pre-compute term frequencies for co-occurrence logic
    dtm = vectorizer.fit_transform(corpus)
    vocab = np.array(vectorizer.get_feature_names_out())

    for i in range(n_expansions):
        print(f"\n--- Expansion Step {i + 1} with Seed: '{current_seed}' ---")

        # 1. Fit Model
        model = KeyNMF(
            n_components=3,
            top_n=10,
            encoder=encoder,
            vectorizer=vectorizer,
            seed_phrase=current_seed,
            seed_exponent=1.5,  # Lower exponent to allow broader capture for expansion
            random_state=42,
        )
        model.fit_transform(corpus)

        # 2. Extract Top Keywords from all topics
        all_top_words = []
        for topic_id, words in model.get_topics(top_k=5):
            all_top_words.extend([w for w, score in words])

        # 3. Find Co-occurring terms in the original DTM
        # Simple simulation: Just add the most frequent remaining word from top topics
        unique_words = list(set(all_top_words))
        if unique_words:
            # In a real implementation, you'd calculate PMI or correlation here
            # For this example, we'll just append the first unique word to the seed
            expansion_word = unique_words[0]
            current_seed = f"{current_seed} {expansion_word}"
            print(
                f"Expanded Seed with: '{expansion_word}' -> New Seed: '{current_seed}'"
            )

        print("\nCurrent Topics:")
        model.print_topics(top_k=5)

    return model


if __name__ == "__main__":
    encoder = LlamaCppEncoder()

    final_model = expand_seed_via_cooccurrence(
        corpus=CORPUS_LG, initial_seed="Economy", encoder=encoder, n_expansions=2
    )

    print("\n--- Final Expanded Topics ---")
    final_model.print_topics()
