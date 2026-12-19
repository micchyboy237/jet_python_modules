"""
Optimized similarity module leveraging jet/adapters features.

This module reuses embedding utilities from jet.adapters.llama_cpp to provide
efficient text similarity calculations with batch processing and model selection.
"""

from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    TypedDict,
    Union,
)

import numpy as np
from jet.adapters.llama_cpp.embed_utils import embed_batch
from jet.adapters.llama_cpp.model_utils import get_models
from jet.adapters.llama_cpp.vector_utils import (
    vector_search,
)

# Type definitions
EmbedModelType = str
SimilarityMetric = Literal["cosine", "dot", "euclidean"]
ClusteringMode = Literal["agglomerative", "dbscan", "kmeans"]


class SimilarityResult(TypedDict):
    text: str
    score: float
    index: int
    id: Optional[str]


class FilterResult(TypedDict):
    best_match: str
    best_score: float
    best_index: int


class ClusterResult(TypedDict):
    label: int
    texts: List[str]


class GroupedResult(TypedDict):
    headers: List[str]
    contents: List[str]
    doc_indexes: List[int]
    source_urls: List[str]
    average_score: Optional[float]
    max_score: Optional[float]
    scores: Optional[List[float]]
    documents: Union[List[Any], List[Any]]


class HeaderDocument(TypedDict):
    header: str
    content: str
    url: str


class HeaderDocumentWithScore(TypedDict):
    header: str
    content: str
    url: str
    score: float


class SimilarResult(TypedDict):
    text: str
    score: float


class InfoStats(TypedDict):
    top_score: float
    avg_top_score: float
    median_score: float
    num_results: int
    avg_word_count: float
    word_diversity: float


# Default model - using nomic-v2-moe which is currently loaded
DEFAULT_EMBED_MODEL: EmbedModelType = "nomic-v2-moe"


def _get_available_models() -> List[str]:
    """Get list of available embedding models from the server."""
    try:
        models_response = get_models()
        return [model["id"] for model in models_response.get("data", [])]
    except Exception:
        # Fallback to known models from all_embed_models.json
        return [
            "all-minilm-l12",
            "embeddinggemma-2",
            "embeddinggemma-300m",
            "nomic-v1.5",
            "nomic-v2-moe",
            "qwen3-0.6b",
            "qwen3-4b",
        ]


def _validate_model(model_name: EmbedModelType) -> EmbedModelType:
    """Validate and normalize model name."""
    available = _get_available_models()
    if model_name not in available:
        # Try to find a match by alias or fallback to default
        print(
            f"Warning: Model '{model_name}' not found. Using default: {DEFAULT_EMBED_MODEL}"
        )
        return DEFAULT_EMBED_MODEL
    return model_name


def _embed_texts(
    texts: List[str],
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
    return_format: Literal["numpy", "list"] = "numpy",
) -> np.ndarray:
    """
    Embed a list of texts using batch processing.

    Optimized to minimize API calls by processing all texts in batches.
    """
    if not texts:
        return np.array([])

    model_name = _validate_model(model_name)

    # Use embed_batch for efficient batch processing
    embeddings = embed_batch(
        texts=texts,
        model=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
        return_format=return_format,
    )

    if return_format == "list":
        return np.array(embeddings)
    return embeddings


def _embed_combined(
    query: Union[str, List[str]],
    docs: List[str],
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    query_prefix: Optional[str] = None,
    doc_prefix: Optional[str] = None,
    batch_size: int = 32,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Embed query and documents together in a single batch to minimize API calls.

    This is more efficient than separate embedding calls as it reduces overhead.
    """
    # Normalize query to list
    if isinstance(query, str):
        queries = [query]
    else:
        queries = list(query)

    # Apply prefixes if provided
    if query_prefix:
        queries = [f"{query_prefix}{q}" for q in queries]
    if doc_prefix:
        docs = [f"{doc_prefix}{d}" for d in docs]

    # Combine all texts for single batch processing
    all_texts = queries + docs
    all_embeddings = _embed_texts(
        texts=all_texts,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Split back into query and doc embeddings
    num_queries = len(queries)
    query_embeddings = all_embeddings[:num_queries]
    doc_embeddings = all_embeddings[num_queries:]

    return query_embeddings, doc_embeddings


def _compute_cosine_similarity_matrix(
    query_embs: np.ndarray, doc_embs: np.ndarray
) -> np.ndarray:
    """
    Compute cosine similarity between query and document embeddings.

    Handles both 1D and 2D arrays properly.

    Args:
        query_embs: Query embeddings (n_queries, dim) or (dim,)
        doc_embs: Document embeddings (n_docs, dim)

    Returns:
        Similarity matrix (n_queries, n_docs)
    """
    # Ensure 2D
    if query_embs.ndim == 1:
        query_embs = query_embs.reshape(1, -1)
    if doc_embs.ndim == 1:
        doc_embs = doc_embs.reshape(1, -1)

    # Normalize embeddings
    query_norms = query_embs / (
        np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-8
    )
    doc_norms = doc_embs / (np.linalg.norm(doc_embs, axis=1, keepdims=True) + 1e-8)

    # Compute similarity matrix
    similarities = np.dot(query_norms, doc_norms.T)

    return similarities


def sentence_similarity(
    base_sentence: str,
    sentences_to_compare: Union[str, List[str]],
    *,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[float]:
    """
    Calculate similarity between a base sentence and other sentences.

    Optimized by combining all texts into a single embedding batch.

    Args:
        base_sentence: The reference sentence
        sentences_to_compare: Single sentence or list of sentences to compare
        model_name: Embedding model to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of similarity scores (cosine similarity)
    """
    if isinstance(sentences_to_compare, str):
        sentences_to_compare = [sentences_to_compare]

    if not sentences_to_compare:
        return []

    # Combine base sentence with comparison sentences for efficient batching
    all_texts = [base_sentence] + sentences_to_compare
    embeddings = _embed_texts(
        texts=all_texts,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # First embedding is the base sentence
    base_emb = embeddings[0]  # 1D array
    compare_embs = embeddings[1:]  # 2D array

    # Calculate cosine similarities using helper
    similarities = _compute_cosine_similarity_matrix(base_emb, compare_embs)

    return similarities.flatten().tolist()


def query_similarity_scores(
    query: Union[str, List[str]],
    texts: Union[str, List[str]],
    threshold: float = 0.0,
    model: Union[EmbedModelType, List[EmbedModelType]] = DEFAULT_EMBED_MODEL,
    fuse_method: Literal["average", "max", "min"] = "average",
    ids: Optional[List[str]] = None,
    metrics: SimilarityMetric = "cosine",
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[SimilarityResult]:
    """
    Calculate similarity scores between queries and texts.

    Optimized by combining all queries and texts into single embedding batches.
    Supports multiple models with fusion strategies.

    Args:
        query: Query string or list of queries
        texts: Text string or list of texts to compare against
        threshold: Minimum similarity threshold
        model: Single model or list of models for ensemble
        fuse_method: How to combine results from multiple models
        ids: Optional IDs for texts
        metrics: Similarity metric to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of SimilarityResult dicts sorted by score
    """
    # Validate fuse_method early
    if fuse_method not in ("average", "max", "min"):
        raise ValueError(
            f"Unknown fusion method: {fuse_method}. Must be 'average', 'max', or 'min'"
        )

    # Normalize inputs
    if isinstance(query, str):
        queries = [query]
    else:
        queries = list(query)

    if isinstance(texts, str):
        texts_list = [texts]
    else:
        texts_list = list(texts)

    if not texts_list:
        return []

    # Handle single or multiple models
    if isinstance(model, str):
        models = [model]
    else:
        models = list(model)

    all_results = []

    for model_name in models:
        model_name = _validate_model(model_name)

        # Embed all queries and texts together for efficiency
        query_embs, doc_embs = _embed_combined(
            query=queries,
            docs=texts_list,
            model_name=model_name,
            batch_size=batch_size,
            show_progress=show_progress,
        )

        # Calculate similarities for each query
        for i, query_emb in enumerate(query_embs):
            if metrics == "cosine":
                # Use helper that handles 1D/2D properly
                scores = _compute_cosine_similarity_matrix(
                    query_emb, doc_embs
                ).flatten()
            elif metrics == "dot":
                # For dot product, ensure proper dimensions
                if query_emb.ndim == 1:
                    scores = np.dot(doc_embs, query_emb).flatten()
                else:
                    scores = np.dot(doc_embs, query_emb.flatten()).flatten()
            elif metrics == "euclidean":
                # Convert euclidean distance to similarity
                if query_emb.ndim == 1:
                    distances = np.linalg.norm(doc_embs - query_emb, axis=1)
                else:
                    distances = np.linalg.norm(doc_embs - query_emb.flatten(), axis=1)
                scores = 1 / (1 + distances)
            else:
                raise ValueError(f"Unknown metric: {metrics}")

            # Create results for this query
            for j, score in enumerate(scores):
                if score >= threshold:
                    result: SimilarityResult = {
                        "text": texts_list[j],
                        "score": float(score),
                        "index": j,
                        "id": ids[j] if ids and j < len(ids) else None,
                    }
                    all_results.append((model_name, result))

    # Fuse results from multiple models if needed
    if len(models) > 1:
        fused_results = fuse_all_results(
            [
                {"model": m, "results": [r for mn, r in all_results if mn == m]}
                for m in models
            ],
            method=fuse_method,
        )
        return fused_results

    # Return results sorted by score
    results_only = [r for _, r in all_results]
    results_only.sort(key=lambda x: x["score"], reverse=True)
    return results_only


def fuse_all_results(
    results: List[Dict[str, Any]],
    method: str = "average",
) -> List[SimilarityResult]:
    """
    Fuse similarity results from multiple models.

    Args:
        results: List of dicts with 'model' and 'results' keys
        method: Fusion method ('average', 'max', 'min')

    Returns:
        Fused and sorted similarity results
    """
    # Validate method
    if method not in ("average", "max", "min"):
        raise ValueError(
            f"Unknown fusion method: {method}. Must be 'average', 'max', or 'min'"
        )

    # Collect all unique texts
    text_scores: Dict[str, List[float]] = {}
    text_info: Dict[str, Dict] = {}

    for model_result in results:
        for result in model_result.get("results", []):
            text = result["text"]
            score = result["score"]

            if text not in text_scores:
                text_scores[text] = []
                text_info[text] = {
                    "index": result.get("index"),
                    "id": result.get("id"),
                }

            text_scores[text].append(score)

    # Fuse scores
    fused_results = []
    for text, scores in text_scores.items():
        if method == "average":
            fused_score = sum(scores) / len(scores)
        elif method == "max":
            fused_score = max(scores)
        elif method == "min":
            fused_score = min(scores)
        else:
            # This should never happen due to validation above
            raise ValueError(f"Unknown fusion method: {method}")

        fused_results.append(
            {
                "text": text,
                "score": float(fused_score),
                "index": text_info[text]["index"],
                "id": text_info[text]["id"],
            }
        )

    # Sort by score
    fused_results.sort(key=lambda x: x["score"], reverse=True)
    return fused_results


def filter_highest_similarity(
    query: str,
    candidates: List[str],
    *,
    model_name: str = DEFAULT_EMBED_MODEL,
    similarity_metric: SimilarityMetric = "cosine",
    threshold: Optional[float] = None,
    batch_size: int = 32,
    show_progress: bool = False,
) -> FilterResult:
    """
    Find the candidate with highest similarity to the query.

    Optimized by embedding query and all candidates together.

    Args:
        query: The query text
        candidates: List of candidate texts
        model_name: Embedding model to use
        similarity_metric: Metric to use for similarity
        threshold: Optional minimum threshold
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        FilterResult with best match information
    """
    if not candidates:
        raise ValueError("Candidates list cannot be empty")

    # Embed query and candidates together
    query_emb, doc_embs = _embed_combined(
        query=query,
        docs=candidates,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # query_emb is (1, dim), extract as 1D
    query_emb_1d = query_emb[0] if query_emb.ndim > 1 else query_emb

    # Calculate similarities
    if similarity_metric == "cosine":
        scores = _compute_cosine_similarity_matrix(query_emb_1d, doc_embs).flatten()
    elif similarity_metric == "dot":
        scores = np.dot(doc_embs, query_emb_1d).flatten()
    elif similarity_metric == "euclidean":
        distances = np.linalg.norm(doc_embs - query_emb_1d, axis=1)
        scores = 1 / (1 + distances)
    else:
        raise ValueError(f"Unknown metric: {similarity_metric}")

    # Find best match
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    if threshold is not None and best_score < threshold:
        # No match above threshold
        return {
            "best_match": "",
            "best_score": 0.0,
            "best_index": -1,
        }

    return {
        "best_match": candidates[best_idx],
        "best_score": best_score,
        "best_index": best_idx,
    }


def search_similarities(
    query: str,
    candidates: List[str],
    *,
    model_name: str = DEFAULT_EMBED_MODEL,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[SimilarityResult]:
    """
    Search for similar texts to the query.

    Uses optimized vector_search from adapters if available, otherwise uses
    batch embedding approach.

    Args:
        query: The query text
        candidates: List of candidate texts
        model_name: Embedding model to use
        threshold: Minimum similarity threshold
        top_n: Maximum number of results to return
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of SimilarityResult sorted by similarity
    """
    if not candidates:
        return []

    # Use vector_search utility which is already optimized
    results = vector_search(
        query=query,
        documents=candidates,
        top_n=top_n,
        return_embeddings=False,
        embed_model=model_name,
    )

    # Convert to SimilarityResult format
    similarity_results = []
    for result in results:
        if threshold is None or result["score"] >= threshold:
            similarity_results.append(
                {
                    "text": result["text"],
                    "score": result["score"],
                    "index": result["index"],
                    "id": None,
                }
            )

    return similarity_results


def get_text_groups(
    texts: List[str],
    threshold: float = 0.75,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[List[str]]:
    """
    Group similar texts together based on similarity threshold.

    Optimized by embedding all texts in a single batch.

    Args:
        texts: List of texts to group
        threshold: Similarity threshold for grouping
        model_name: Embedding model to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of groups, where each group is a list of similar texts
    """
    if not texts:
        return []

    # Embed all texts at once
    embeddings = _embed_texts(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Calculate pairwise similarities using helper
    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    # Group texts using simple clustering
    groups: List[List[str]] = []
    assigned = set()

    for i in range(len(texts)):
        if i in assigned:
            continue

        # Start a new group
        group = [texts[i]]
        assigned.add(i)

        # Find all similar texts
        for j in range(i + 1, len(texts)):
            if j not in assigned and sim_matrix[i, j] >= threshold:
                group.append(texts[j])
                assigned.add(j)

        groups.append(group)

    return groups


def filter_similar_texts(
    texts: List[str],
    threshold: float = 0.7,
    show_progress: bool = False,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
) -> List[str]:
    """
    Filter out similar texts, keeping only one from each similar group.

    Args:
        texts: List of texts to filter
        threshold: Similarity threshold
        show_progress: Whether to show progress bar
        model_name: Embedding model to use
        batch_size: Batch size for embedding

    Returns:
        Filtered list with duplicates removed
    """
    if not texts:
        return []

    groups = get_text_groups(
        texts=texts,
        threshold=threshold,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Keep first text from each group
    return [group[0] for group in groups]


def filter_different_texts(
    texts: List[str],
    threshold: float = 0.7,
    show_progress: bool = False,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
) -> List[str]:
    """
    Filter to keep only texts that are different from each other.

    Alias for filter_similar_texts.
    """
    return filter_similar_texts(
        texts=texts,
        threshold=threshold,
        show_progress=show_progress,
        model_name=model_name,
        batch_size=batch_size,
    )


def get_similar_texts(
    texts: List[str],
    threshold: float = 0.7,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[dict[str, str]]:
    """
    Get pairs of similar texts.

    Args:
        texts: List of texts
        threshold: Similarity threshold
        model_name: Embedding model to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of dicts with 'text1', 'text2', and 'score' keys
    """
    if not texts:
        return []

    # Embed all texts
    embeddings = _embed_texts(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Calculate pairwise similarities
    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    similar_pairs = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            score = float(sim_matrix[i, j])
            if score >= threshold:
                similar_pairs.append(
                    {
                        "text1": texts[i],
                        "text2": texts[j],
                        "score": score,
                    }
                )

    return similar_pairs


def get_different_texts(
    texts: List[str],
    threshold: float = 0.7,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[dict[str, str]]:
    """
    Get pairs of different texts.

    Args:
        texts: List of texts
        threshold: Similarity threshold (texts below this are considered different)
        model_name: Embedding model to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of dicts with 'text1', 'text2', and 'score' keys
    """
    if not texts:
        return []

    # Embed all texts
    embeddings = _embed_texts(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Calculate pairwise similarities
    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    different_pairs = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            score = float(sim_matrix[i, j])
            if score < threshold:
                different_pairs.append(
                    {
                        "text1": texts[i],
                        "text2": texts[j],
                        "score": score,
                    }
                )

    return different_pairs


def similars(texts: List[str], **kwargs) -> List[dict[str, str]]:
    """Alias for get_similar_texts."""
    return get_similar_texts(texts, **kwargs)


def differences(texts: List[str], **kwargs) -> List[dict[str, str]]:
    """Alias for get_different_texts."""
    return get_different_texts(texts, **kwargs)


def compare_text_pairs(
    texts: List[str],
    threshold: float = 0.7,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[dict[str, List[str]]]:
    """
    Compare all text pairs and group similar ones.

    Args:
        texts: List of texts
        threshold: Similarity threshold
        model_name: Embedding model to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of dicts mapping each text to its similar texts
    """
    similar_pairs = get_similar_texts(
        texts=texts,
        threshold=threshold,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Build adjacency list
    similarity_map: Dict[str, List[str]] = {text: [] for text in texts}
    for pair in similar_pairs:
        similarity_map[pair["text1"]].append(pair["text2"])
        similarity_map[pair["text2"]].append(pair["text1"])

    return [{"text": text, "similar": sims} for text, sims in similarity_map.items()]


def has_close_match(
    text: str,
    texts: List[str],
    threshold: float = 0.7,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
) -> bool:
    """
    Check if any text in the list is similar to the given text.

    Args:
        text: The text to check
        texts: List of texts to compare against
        threshold: Similarity threshold
        model_name: Embedding model to use
        batch_size: Batch size for embedding

    Returns:
        True if a close match exists
    """
    if not texts:
        return False

    result = filter_highest_similarity(
        query=text,
        candidates=texts,
        model_name=model_name,
        threshold=threshold,
        batch_size=batch_size,
    )

    return result["best_index"] != -1


def group_similar_texts(
    texts: List[str],
    threshold: float = 0.8,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    embeddings: Optional[np.ndarray] = None,
    ids: Optional[List[str]] = None,
    mode: ClusteringMode = "agglomerative",
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[ClusterResult]:
    """
    Group similar texts using clustering.

    Args:
        texts: List of texts to cluster
        threshold: Similarity threshold
        model_name: Embedding model to use
        embeddings: Pre-computed embeddings (optional)
        ids: Optional IDs for texts
        mode: Clustering mode
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of ClusterResult with labels and grouped texts
    """
    if not texts:
        return []

    # Get embeddings
    if embeddings is None:
        embeddings = _embed_texts(
            texts=texts,
            model_name=model_name,
            batch_size=batch_size,
            show_progress=show_progress,
        )

    # Simple agglomerative clustering based on threshold
    clusters: Dict[int, List[str]] = {}
    cluster_labels: Dict[int, int] = {}
    next_label = 0

    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    for i in range(len(texts)):
        if i in cluster_labels:
            continue

        # Start new cluster
        cluster_labels[i] = next_label
        clusters[next_label] = [texts[i]]

        # Find similar texts
        for j in range(i + 1, len(texts)):
            if j not in cluster_labels and sim_matrix[i, j] >= threshold:
                cluster_labels[j] = next_label
                clusters[next_label].append(texts[j])

        next_label += 1

    # Convert to ClusterResult format
    results = []
    for label, cluster_texts in clusters.items():
        results.append(
            {
                "label": label,
                "texts": cluster_texts,
            }
        )

    return results


def group_similar_headers(
    docs: Union[List[HeaderDocument], List[HeaderDocumentWithScore]],
    threshold: float = 0.7,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
    batch_size: int = 32,
    show_progress: bool = False,
) -> List[GroupedResult]:
    """
    Group similar document headers.

    Args:
        docs: List of header documents
        threshold: Similarity threshold
        model_name: Embedding model to use
        batch_size: Batch size for embedding
        show_progress: Whether to show progress bar

    Returns:
        List of GroupedResult with grouped documents
    """
    if not docs:
        return []

    # Extract headers
    headers = [doc["header"] for doc in docs]

    # Get embeddings
    embeddings = _embed_texts(
        texts=headers,
        model_name=model_name,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    # Calculate similarities
    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    # Group similar headers
    groups: List[GroupedResult] = []
    assigned = set()

    for i in range(len(docs)):
        if i in assigned:
            continue

        # Start new group
        group_docs = [docs[i]]
        group_headers = [docs[i]["header"]]
        group_contents = [docs[i]["content"]]
        group_indexes = [i]
        group_urls = [docs[i].get("url", "")]
        group_scores = [docs[i].get("score")] if "score" in docs[i] else []
        assigned.add(i)

        # Find similar headers
        for j in range(i + 1, len(docs)):
            if j not in assigned and sim_matrix[i, j] >= threshold:
                group_docs.append(docs[j])
                group_headers.append(docs[j]["header"])
                group_contents.append(docs[j]["content"])
                group_indexes.append(j)
                group_urls.append(docs[j].get("url", ""))
                if "score" in docs[j]:
                    group_scores.append(docs[j]["score"])
                assigned.add(j)

        # Calculate average and max scores
        avg_score = sum(group_scores) / len(group_scores) if group_scores else None
        max_score = max(group_scores) if group_scores else None

        groups.append(
            {
                "headers": group_headers,
                "contents": group_contents,
                "doc_indexes": group_indexes,
                "source_urls": group_urls,
                "average_score": avg_score,
                "max_score": max_score,
                "scores": group_scores if group_scores else None,
                "documents": group_docs,
            }
        )

    return groups


def cluster_texts(
    texts: List[str],
    embed_fn: Callable[[List[str]], List[List[float]]],
    num_clusters: Optional[int] = None,
    *,
    min_similarity: float = 0.5,
) -> Dict[int, List[str]]:
    """
    Cluster texts using provided embedding function.

    Args:
        texts: List of texts to cluster
        embed_fn: Function to compute embeddings
        num_clusters: Number of clusters (optional)
        min_similarity: Minimum similarity within clusters

    Returns:
        Dictionary mapping cluster labels to lists of texts
    """
    if not texts:
        return {}

    # Get embeddings
    embeddings = np.array(embed_fn(texts))

    # Calculate similarities using helper
    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    # Simple clustering based on similarity threshold
    clusters: Dict[int, List[str]] = {}
    assigned = set()
    cluster_id = 0

    for i in range(len(texts)):
        if i in assigned:
            continue

        clusters[cluster_id] = [texts[i]]
        assigned.add(i)

        for j in range(i + 1, len(texts)):
            if j not in assigned and sim_matrix[i, j] >= min_similarity:
                clusters[cluster_id].append(texts[j])
                assigned.add(j)

        cluster_id += 1

    return clusters


def filter_low_similarity_clusters(
    cluster_texts: Dict[int, List[str]],
    embed_fn: Callable[[List[str]], List[List[float]]],
    min_similarity: float,
) -> Dict[int, List[str]]:
    """
    Filter out clusters with low internal similarity.

    Args:
        cluster_texts: Dictionary of clusters
        embed_fn: Function to compute embeddings
        min_similarity: Minimum average similarity required

    Returns:
        Filtered dictionary of clusters
    """
    filtered = {}

    for label, texts in cluster_texts.items():
        if len(texts) <= 1:
            filtered[label] = texts
            continue

        # Calculate average pairwise similarity
        embeddings = np.array(embed_fn(texts))
        sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

        # Get upper triangle (exclude diagonal)
        n = len(texts)
        indices = np.triu_indices(n, k=1)
        avg_sim = np.mean(sim_matrix[indices])

        if avg_sim >= min_similarity:
            filtered[label] = texts

    return filtered


def find_most_similar_texts(
    texts: List[str],
    embedding_function: Callable[[List[str]], List[List[float]]],
    *,
    threshold: float = 0.25,
    num_decimal: int = 2,
) -> Dict[str, List[SimilarResult]]:
    """
    Find most similar texts for each text in the list.

    Args:
        texts: List of texts
        embedding_function: Function to compute embeddings
        threshold: Minimum similarity threshold
        num_decimal: Number of decimal places for scores

    Returns:
        Dictionary mapping each text to its similar texts
    """
    if not texts:
        return {}

    # Get embeddings
    embeddings = np.array(embedding_function(texts))

    # Calculate similarities using helper
    sim_matrix = _compute_cosine_similarity_matrix(embeddings, embeddings)

    results: Dict[str, List[SimilarResult]] = {}

    for i, text in enumerate(texts):
        similar = []
        for j, other_text in enumerate(texts):
            if i != j:
                score = round(float(sim_matrix[i, j]), num_decimal)
                if score >= threshold:
                    similar.append(
                        {
                            "text": other_text,
                            "score": score,
                        }
                    )

        # Sort by score
        similar.sort(key=lambda x: x["score"], reverse=True)
        results[text] = similar

    return results


def compute_info(results: List[SimilarityResult], top_n: int = 10) -> InfoStats:
    """
    Compute statistics about similarity results.

    Args:
        results: List of similarity results
        top_n: Number of top results to consider

    Returns:
        InfoStats with various statistics
    """
    if not results:
        return {
            "top_score": 0.0,
            "avg_top_score": 0.0,
            "median_score": 0.0,
            "num_results": 0,
            "avg_word_count": 0.0,
            "word_diversity": 0.0,
        }

    scores = [r["score"] for r in results]
    top_scores = scores[:top_n]

    # Calculate word statistics
    all_words = set()
    total_words = 0
    for r in results:
        words = r["text"].split()
        total_words += len(words)
        all_words.update(words)

    num_results = len(results)
    avg_word_count = total_words / num_results if num_results > 0 else 0.0
    word_diversity = len(all_words) / total_words if total_words > 0 else 0.0

    return {
        "top_score": max(scores) if scores else 0.0,
        "avg_top_score": sum(top_scores) / len(top_scores) if top_scores else 0.0,
        "median_score": float(np.median(scores)),
        "num_results": num_results,
        "avg_word_count": avg_word_count,
        "word_diversity": word_diversity,
    }


# Legacy functions maintained for compatibility
def filter_highest_similarity_old(
    query: str,
    candidates: List[str],
    *,
    model_name: str = DEFAULT_EMBED_MODEL,
    threshold: Optional[float] = None,
) -> FilterResult:
    """Legacy version - use filter_highest_similarity instead."""
    return filter_highest_similarity(
        query=query,
        candidates=candidates,
        model_name=model_name,
        threshold=threshold,
    )


def score_texts_similarity(
    text1: str,
    text2: str,
    isjunk: Optional[Callable[[str], bool]] = None,
) -> float:
    """
    Score similarity between two texts using character-level comparison.

    Note: This is a legacy function that doesn't use embeddings.
    """
    # Simple ratio calculation (could be enhanced with difflib)
    if not text1 or not text2:
        return 0.0

    # Count matching characters
    common = sum(1 for c in text1 if c in text2)
    total = len(text1) + len(text2)

    return 2.0 * common / total if total > 0 else 0.0


def are_texts_similar(
    text1: str,
    text2: str,
    threshold: float = 0.7,
    model_name: EmbedModelType = DEFAULT_EMBED_MODEL,
) -> bool:
    """
    Check if two texts are similar.

    Args:
        text1: First text
        text2: Second text
        threshold: Similarity threshold
        model_name: Embedding model to use

    Returns:
        True if texts are similar
    """
    score = sentence_similarity(text1, [text2], model_name=model_name)[0]
    return score >= threshold


def preprocess_text(text: str) -> str:
    """
    Preprocess text for better embedding quality.

    Args:
        text: Input text

    Returns:
        Preprocessed text
    """
    # Basic preprocessing
    text = text.strip()
    text = " ".join(text.split())  # Normalize whitespace
    return text


def plot_text_embeddings(
    texts: List[str],
    embeddings: List[List[float]],
    title: str = "Text Embeddings Visualization",
) -> None:
    """
    Plot text embeddings (requires matplotlib).

    Args:
        texts: List of texts
        embeddings: List of embedding vectors
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE

        # Reduce to 2D for visualization
        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = tsne.fit_transform(np.array(embeddings))

        plt.figure(figsize=(10, 8))
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])

        # Add labels
        for i, text in enumerate(texts):
            plt.annotate(
                text[:30] + "..." if len(text) > 30 else text,
                (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                fontsize=8,
            )

        plt.title(title)
        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib and sklearn required for plotting")


def is_not_alnum(s) -> bool:
    """Check if string contains non-alphanumeric characters."""
    return not s.isalnum()


def get_word_index_from_ngrams(word: str, ngrams: List[str]) -> int:
    """Get index of word in ngrams list."""
    for i, ngram in enumerate(ngrams):
        if word in ngram:
            return i
    return -1


def get_ngrams_by_word(
    word: str,
    text: str,
    n: int = 1,
    ignore_punctuation: bool = False,
) -> List[str]:
    """Get ngrams containing a specific word."""
    words = text.split()
    if ignore_punctuation:
        words = [w.strip(".,!?;:") for w in words]

    ngrams = []
    for i in range(len(words) - n + 1):
        ngram = " ".join(words[i : i + n])
        if word in ngram:
            ngrams.append(ngram)

    return ngrams


def score_word_placement_similarity(
    word: str,
    text1: str,
    text2: str,
    n: int = 1,
) -> float:
    """Score similarity based on word placement in texts."""
    # Get word positions in each text
    words1 = text1.split()
    words2 = text2.split()

    # Find all positions of the word in each text
    positions1 = [i for i, w in enumerate(words1) if word in w]
    positions2 = [i for i, w in enumerate(words2) if word in w]

    if not positions1 or not positions2:
        return 0.0

    # Compare average positions
    avg_pos1 = sum(positions1) / len(positions1)
    avg_pos2 = sum(positions2) / len(positions2)

    max_len = max(len(words1), len(words2))
    if max_len == 0:
        return 0.0

    pos_diff = abs(avg_pos1 - avg_pos2) / max_len
    return max(0.0, 1.0 - pos_diff)


def has_approximately_same_word_placement(
    word: str,
    text: str,
    texts: List[str],
    n: int = 1,
    threshold: float = 0.8,
) -> bool:
    """Check if word has approximately same placement across texts."""
    # Get base position in reference text
    words_base = text.split()
    positions_base = [i for i, w in enumerate(words_base) if word in w]

    if not positions_base:
        return False

    avg_pos_base = sum(positions_base) / len(positions_base)
    max_len_base = len(words_base)

    for other_text in texts:
        words_other = other_text.split()
        positions_other = [i for i, w in enumerate(words_other) if word in w]

        if not positions_other:
            return False

        avg_pos_other = sum(positions_other) / len(positions_other)
        max_len = max(max_len_base, len(words_other))

        if max_len == 0:
            return False

        pos_diff = abs(avg_pos_base - avg_pos_other) / max_len
        score = max(0.0, 1.0 - pos_diff)

        if score < threshold:
            return False

    return True


class TextComparator:
    """Utility class for comparing texts."""

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        return preprocess_text(text.lower())

    def contains_segments(self, text1: str, text2: str) -> bool:
        """Check if text1 contains segments from text2."""
        words1 = set(self.normalize(text1).split())
        words2 = set(self.normalize(text2).split())
        return len(words1 & words2) > 0

    def has_improved_spelling(self, updated_text: str, base_text: str) -> bool:
        """Check if updated text has improved spelling compared to base."""
        # Simple heuristic: shorter text with similar content might be improved
        normalized_updated = self.normalize(updated_text)
        normalized_base = self.normalize(base_text)

        if len(normalized_updated) < len(normalized_base):
            similarity = score_texts_similarity(normalized_updated, normalized_base)
            return similarity > 0.8

        return False

    def calculate_similarity_ratio(self, text1: str, text2: str) -> float:
        """Calculate similarity ratio between two texts."""
        return score_texts_similarity(
            self.normalize(text1),
            self.normalize(text2),
        )
