from typing import List, TypedDict

import numpy as np
from jet.adapters.llama_cpp.embed_utils import embed
from jet.adapters.llama_cpp.vector_utils import cosine_similarity

DEFAULT_EMBED_MODEL = "nomic-embed:1.5"


class SimilarWord(TypedDict):
    """Represents a similar word with its similarity score."""

    word: str
    score: float
    index: int


class WordSimilarityResult(TypedDict):
    """Represents the similarity results for a single input word."""

    input_word: str
    similar_words: List[SimilarWord]


def find_similar_words_accurate(
    input_words: List[str],
    base_words: List[str],
    top_n: int = 5,
    threshold: float = 0.4,
    model_name: str = DEFAULT_EMBED_MODEL,
) -> List[WordSimilarityResult]:
    """
    Find similar words from base_words for each word in input_words using embeddings.

    Args:
        input_words: List of words to find similarities for
        base_words: List of candidate words to search within
        top_n: Maximum number of similar words to return per input word
        threshold: Minimum similarity score (cosine similarity) to include results
        model_name: Embedding model to use (see all_embed_models.json for options)

    Returns:
        List of dictionaries containing similar words with their scores
    """
    if not input_words or not base_words:
        return []

    # Combine all words and embed in a single call
    all_words = input_words + base_words
    all_embeddings = embed(
        text=all_words,
        model=model_name,
        return_format="numpy",
        show_progress=False,
    )

    # Ensure embeddings are 2D arrays
    if all_embeddings.ndim == 1:
        all_embeddings = all_embeddings.reshape(1, -1)

    # Split embeddings back into input and base
    num_input = len(input_words)
    input_embeddings = all_embeddings[:num_input]
    base_embeddings = all_embeddings[num_input:]

    results: List[WordSimilarityResult] = []

    for i, input_word in enumerate(input_words):
        # Calculate cosine similarity between this input word and all base words
        query_emb = input_embeddings[i]  # Get 1D array for single query
        similarities = cosine_similarity(query_emb, base_embeddings)

        # Filter by threshold and get indices sorted by similarity
        valid_indices = np.where(similarities >= threshold)[0]

        if len(valid_indices) == 0:
            continue

        # Sort by similarity score (descending)
        sorted_indices = valid_indices[np.argsort(-similarities[valid_indices])]

        # Take top_n results
        top_indices = sorted_indices[:top_n]

        # Build result entries
        word_results: List[SimilarWord] = []
        for idx in top_indices:
            word_results.append(
                {
                    "word": base_words[idx],
                    "score": float(similarities[idx]),
                    "index": int(idx),
                }
            )

        results.append(
            {
                "input_word": input_word,
                "similar_words": word_results,
            }
        )

    return results


if __name__ == "__main__":
    # Test data
    input_words = ["happy", "sad", "fast"]
    base_words = [
        "joyful",
        "cheerful",
        "content",
        "pleased",
        "delighted",
        "unhappy",
        "melancholy",
        "depressed",
        "gloomy",
        "sorrowful",
        "quick",
        "rapid",
        "swift",
        "speedy",
        "brisk",
        "slow",
        "sluggish",
        "leisurely",
        "gradual",
        "unhurried",
        "angry",
        "frustrated",
        "annoyed",
        "irritated",
        "furious",
    ]

    print("Finding similar words...\n")
    results = find_similar_words_accurate(
        input_words=input_words,
        base_words=base_words,
        top_n=5,
        threshold=0.4,
        model_name=DEFAULT_EMBED_MODEL,
    )

    for result in results:
        print(f"\n{result['input_word'].upper()}:")
        for similar in result["similar_words"]:
            print(f"  {similar['word']}: {similar['score']:.3f}")
