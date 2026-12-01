"""
Vector-Based Stratified Sampling Module

Provides robust tools for stratified sampling using semantic embeddings.
Useful for unstructured data (text, images) or high-dimensional features
where traditional categorical strata are insufficient.

Dependencies:
    - numpy
    - pandas
    - scikit-learn (for clustering)
    - sentence-transformers (optional, for text embeddings)
"""

import logging
from typing import Callable, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStratifiedSampler:
    """
    Performs stratified sampling by clustering data in vector space.

    This class converts data into vectors (either provided or generated via
    an embedding function), clusters them to form semantic strata, and then
    samples from each stratum to ensure representativeness.
    """

    def __init__(
        self,
        n_clusters: int = 10,
        embedding_func: Optional[Callable] = None,
        use_minibatch: bool = False,
        random_state: Optional[int] = 42,
        min_samples_per_cluster: int = 1,
    ):
        """
        Initialize the sampler.

        Parameters
        ----------
        n_clusters : int
            Number of semantic strata (clusters) to create.
        embedding_func : Callable, optional
            Function that takes a list of items and returns a 2D numpy array
            of embeddings. If None, input data must already be numeric vectors.
        use_minibatch : bool
            Use MiniBatchKMeans for large datasets (>10k samples).
        random_state : int, optional
            Random seed for reproducibility.
        min_samples_per_cluster : int
            Minimum number of samples to draw from each cluster.
        """
        self.n_clusters = n_clusters
        self.embedding_func = embedding_func
        self.use_minibatch = use_minibatch
        self.random_state = random_state
        self.min_samples_per_cluster = min_samples_per_cluster
        self.model_ = None
        self.labels_ = None
        self.embeddings_ = None

    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray, List],
        embedding_column: Optional[str] = None,
    ) -> "VectorStratifiedSampler":
        """
        Fit the clustering model on the data.

        Parameters
        ----------
        data : DataFrame, ndarray, or List
            Input data. If DataFrame and embedding_column is provided,
            that column is used for embedding. Otherwise, data is treated
            as raw numeric vectors or items to be embedded.
        embedding_column : str, optional
            Column name containing text/items to embed.

        Returns
        -------
        self
        """
        # 1. Generate or Extract Embeddings
        if self.embedding_func is not None:
            logger.info("Generating embeddings...")
            if isinstance(data, pd.DataFrame) and embedding_column:
                items_to_embed = data[embedding_column].tolist()
            elif isinstance(data, list):
                items_to_embed = data
            else:
                raise ValueError(
                    "When embedding_func is provided, data must be DataFrame with embedding_column or a List."
                )

            self.embeddings_ = np.array(self.embedding_func(items_to_embed))
        else:
            # Assume data is already numeric vectors
            if isinstance(data, pd.DataFrame):
                self.embeddings_ = data.values
            elif isinstance(data, np.ndarray):
                self.embeddings_ = data
            else:
                raise TypeError(
                    "Data must be DataFrame or ndarray if no embedding_func is provided."
                )

        # Handle NaNs in embeddings
        if np.isnan(self.embeddings_).any():
            logger.warning("NaNs found in embeddings. Filling with zeros.")
            self.embeddings_ = np.nan_to_num(self.embeddings_)

        # 2. Cluster
        logger.info(f"Clustering into {self.n_clusters} strata...")
        if self.use_minibatch:
            self.model_ = MiniBatchKMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                batch_size=1024,
            )
        else:
            self.model_ = KMeans(
                n_clusters=self.n_clusters, random_state=self.random_state, n_init=10
            )

        self.labels_ = self.model_.fit_predict(self.embeddings_)

        logger.info(
            f"Clustering complete. Silhouette Score: {self._calculate_silhouette():.3f}"
        )
        return self

    def _calculate_silhouette(self) -> float:
        """Calculate silhouette score for cluster quality."""
        unique_labels = np.unique(self.labels_)
        if len(unique_labels) < 2:
            return 0.0
        return silhouette_score(self.embeddings_, self.labels_)

    def get_representative_samples(
        self,
        sample_size: Union[int, float],
        original_data: Optional[pd.DataFrame] = None,
    ) -> Union[pd.DataFrame, np.ndarray]:
        """
        Get representative samples from each cluster.

        Parameters
        ----------
        sample_size : int or float
            Total number of samples or fraction of total data.
        original_data : DataFrame, optional
            Original dataframe to index back into. If None, returns indices.

        Returns
        -------
        DataFrame or ndarray
            The sampled subset.
        """
        if self.labels_ is None:
            raise RuntimeError("Must call .fit() before sampling.")

        n_total = len(self.labels_)

        # Determine total samples to draw
        if isinstance(sample_size, float):
            n_samples_total = int(n_total * sample_size)
        else:
            n_samples_total = sample_size

        # Calculate per-cluster allocation (proportional)
        cluster_counts = pd.Series(self.labels_).value_counts()
        n_clusters_found = len(cluster_counts)

        samples_per_cluster = {}
        remaining_samples = n_samples_total

        # Initial proportional allocation
        for cluster_id, count in cluster_counts.items():
            proportion = count / n_total
            allocated = max(
                self.min_samples_per_cluster, int(proportion * n_samples_total)
            )
            # Ensure we don't allocate more than exists
            allocated = min(allocated, count)
            samples_per_cluster[cluster_id] = allocated
            remaining_samples -= allocated

        # Distribute remaining samples randomly to clusters with capacity
        cluster_ids = list(samples_per_cluster.keys())
        while remaining_samples > 0:
            for cid in cluster_ids:
                if remaining_samples <= 0:
                    break
                current_max = cluster_counts[cid]
                if samples_per_cluster[cid] < current_max:
                    samples_per_cluster[cid] += 1
                    remaining_samples -= 1

        # Perform Sampling
        sampled_indices = []
        rng = np.random.default_rng(self.random_state)

        for cluster_id, n_draw in samples_per_cluster.items():
            cluster_indices = np.where(self.labels_ == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue

            # Sample without replacement
            chosen = rng.choice(cluster_indices, size=n_draw, replace=False)
            sampled_indices.extend(chosen)

        sampled_indices = np.array(sampled_indices)

        # Return results
        if original_data is not None:
            return original_data.iloc[sampled_indices].reset_index(drop=True)
        else:
            return sampled_indices

    def get_strata_statistics(self) -> pd.DataFrame:
        """Return statistics about the formed strata."""
        if self.labels_ is None:
            raise RuntimeError("Must call .fit() first.")

        stats = []
        unique_labels = np.unique(self.labels_)
        for label in unique_labels:
            mask = self.labels_ == label
            count = np.sum(mask)
            centroid = self.model_.cluster_centers_[label]
            stats.append(
                {
                    "stratum_id": label,
                    "size": count,
                    "centroid_norm": np.linalg.norm(centroid),
                }
            )
        return pd.DataFrame(stats)


def default_text_embedding_func(texts: List[str]) -> np.ndarray:
    """
    Default embedding function using SentenceTransformers.
    Requires 'sentence-transformers' package.
    """
    try:
        from sentence_transformers import SentenceTransformer

        # Use a lightweight model for speed
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings
    except ImportError:
        raise ImportError(
            "sentence-transformers is required for default text embedding. "
            "Install it via: pip install sentence-transformers"
        )
