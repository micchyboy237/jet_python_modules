from typing import List, Optional, TypedDict

import numpy as np
from jet.adapters.llama_cpp.embed_utils import embed
from jet.adapters.llama_cpp.vector_utils import cosine_similarity

DEFAULT_EMBED_MODEL = "nomic-embed:1.5"


class SimilarItem(TypedDict):
    """Represents a similar text item with its similarity score."""

    text: str
    score: float
    index: int


class TextSimilarityResult(TypedDict):
    """Represents the similarity results for a single input text."""

    input_text: str
    similar_texts: List[SimilarItem]


def find_similar_texts_accurate(
    input_texts: List[str],
    base_texts: List[str],
    top_n: Optional[int] = None,
    threshold: float = 0.4,
    model_name: str = DEFAULT_EMBED_MODEL,
) -> List[TextSimilarityResult]:
    """
    Find similar texts from base_texts for each text in input_texts using embeddings.

    Works for any text granularity: words, phrases, sentences, or short documents.
    Exact case-insensitive matches between an input text and a base text are excluded.

    Args:
        input_texts: List of texts to find similarities for
        base_texts: List of candidate texts to search within
        top_n: Maximum number of similar texts to return per input text.
               If None, returns all results that pass the threshold.
        threshold: Minimum similarity score (cosine similarity) to include results.
                   Recommended: 0.6-0.8 for strict similarity, 0.4-0.6 for broader semantic relations
        model_name: Embedding model to use (see all_embed_models.json for options)

    Returns:
        List of dictionaries containing similar texts with their scores
    """
    if not input_texts or not base_texts:
        return []

    # Combine all texts and embed in a single call
    all_texts = input_texts + base_texts
    all_embeddings = embed(
        text=all_texts,
        model=model_name,
        return_format="numpy",
        show_progress=False,
    )

    # Ensure embeddings are 2D arrays
    if all_embeddings.ndim == 1:
        all_embeddings = all_embeddings.reshape(1, -1)

    # Split embeddings back into input and base
    num_input = len(input_texts)
    input_embeddings = all_embeddings[:num_input]
    base_embeddings = all_embeddings[num_input:]

    results: List[TextSimilarityResult] = []

    for i, input_text in enumerate(input_texts):
        # Calculate cosine similarity between this input text and all base texts
        query_emb = input_embeddings[i]  # Get 1D array for single query
        similarities = cosine_similarity(query_emb, base_embeddings)

        # Filter by threshold and get indices sorted by similarity
        valid_indices = np.where(similarities >= threshold)[0]

        if len(valid_indices) == 0:
            continue

        # Sort by similarity score (descending)
        sorted_indices = valid_indices[np.argsort(-similarities[valid_indices])]

        # Take top_n results if specified, otherwise take all
        if top_n is not None:
            top_indices = sorted_indices[:top_n]
        else:
            top_indices = sorted_indices

        # Build result entries, excluding texts that match the input text
        item_results: List[SimilarItem] = []
        for idx in top_indices:
            base_text = base_texts[idx]
            # Skip if the base text is the same as the input text (case-insensitive)
            if base_text.lower() == input_text.lower():
                continue

            item_results.append(
                {
                    "text": base_text,
                    "score": float(similarities[idx]),
                    "index": int(idx),
                }
            )

        # Only add to results if there are any similar texts after filtering
        if item_results:
            results.append(
                {
                    "input_text": input_text,
                    "similar_texts": item_results,
                }
            )

    return results


if __name__ == "__main__":
    # Test data (words, but the function is equally valid for phrases/sentences)
    input_texts = ["happy", "sad", "fast"]
    base_texts = [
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

    print("Finding similar texts...\n")

    # Example 1: With top_n limit
    print("=" * 50)
    print("Example 1: With top_n=5")
    print("=" * 50)
    results = find_similar_texts_accurate(
        input_texts=input_texts,
        base_texts=base_texts,
        top_n=5,
        threshold=0.4,
        model_name=DEFAULT_EMBED_MODEL,
    )

    for result in results:
        print(f"\n{result['input_text'].upper()}:")
        for similar in result["similar_texts"]:
            print(f"  {similar['text']}: {similar['score']:.3f}")

    # Example 2: Without top_n limit (all results above threshold)
    print("\n" + "=" * 50)
    print("Example 2: Without top_n limit (all results above threshold)")
    print("=" * 50)
    results_all = find_similar_texts_accurate(
        input_texts=input_texts,
        base_texts=base_texts,
        top_n=None,  # No limit
        threshold=0.4,
        model_name=DEFAULT_EMBED_MODEL,
    )

    for result in results_all:
        print(
            f"\n{result['input_text'].upper()} ({len(result['similar_texts'])} results):"
        )
        for similar in result["similar_texts"]:
            print(f"  {similar['text']}: {similar['score']:.3f}")

    # Example 3: Phrases as input, long documents as base
    print("\n" + "=" * 50)
    print("Example 3: Phrases (input) vs. long documents (base)")
    print("=" * 50)

    phrase_inputs = [
        "how to train a puppy",
        "best way to save money for retirement",
        "symptoms of the common cold",
    ]

    long_documents = [
        (
            "Puppy Training Guide. House training a new puppy requires patience "
            "and a consistent schedule. Take your puppy outside frequently, "
            "especially after meals and naps. Reward good behavior with treats "
            "and praise. Crate training can help establish a safe space and "
            "speed up potty training. Begin basic commands like sit, stay, and "
            "come as early as eight weeks. Keep sessions short and positive, "
            "and socialize your puppy with different people, sounds, and "
            "environments to prevent fear and aggression later in life."
        ),
        (
            "Retirement Savings Strategies. Building a retirement nest egg "
            "starts with understanding your goals and risk tolerance. Contribute "
            "to tax-advantaged accounts such as a 401(k) or IRA, and take "
            "advantage of any employer match. Automate contributions so saving "
            "becomes consistent. Diversify investments across stocks, bonds, "
            "and other assets to manage risk. Review your plan annually and "
            "adjust as your income, expenses, and life circumstances change. "
            "Avoid withdrawing early to preserve compounding growth."
        ),
        (
            "Common Cold Overview. The common cold is a viral infection of the "
            "upper respiratory tract. Typical symptoms include a runny or stuffy "
            "nose, sore throat, cough, sneezing, mild headache, and low-grade "
            "fever. Symptoms usually appear one to three days after exposure and "
            "last about a week. Rest, hydration, and over-the-counter remedies "
            "can ease discomfort. Antibiotics do not treat colds because they "
            "are caused by viruses. Seek medical care if symptoms worsen or "
            "persist beyond ten days."
        ),
        (
            "Mediterranean Diet and Heart Health. The Mediterranean diet "
            "emphasizes fruits, vegetables, whole grains, legumes, nuts, and "
            "olive oil, with moderate amounts of fish and poultry and limited "
            "red meat. Studies link this eating pattern to lower risks of "
            "cardiovascular disease, stroke, and type 2 diabetes. Key benefits "
            "come from healthy fats, fiber, and antioxidants. Pair the diet with "
            "regular physical activity and avoid excessive processed foods and "
            "added sugars for the greatest benefit."
        ),
    ]

    results_phrases = find_similar_texts_accurate(
        input_texts=phrase_inputs,
        base_texts=long_documents,
        top_n=2,
        threshold=0.4,
        model_name=DEFAULT_EMBED_MODEL,
    )

    for result in results_phrases:
        print(f"\nQUERY: {result['input_text']}")
        for similar in result["similar_texts"]:
            # Truncate long docs for display; index maps back to long_documents
            preview = similar["text"][:80].replace("\n", " ")
            print(
                f"  [{similar['index']}] {preview}...  (score: {similar['score']:.3f})"
            )
