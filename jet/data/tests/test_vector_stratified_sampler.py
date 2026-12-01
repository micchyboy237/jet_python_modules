"""
Unit tests for VectorStratifiedSampling module.
"""

import numpy as np
import pandas as pd
import pytest
from vector_stratified_sampling import VectorStratifiedSampler


class TestVectorStratifiedSampler:
    """Test suite for VectorStratifiedSampler."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create synthetic data with clear clusters
        np.random.seed(42)
        n_samples = 300

        # Cluster 1: Centered at [0,0]
        c1 = np.random.randn(100, 2) + [0, 0]
        # Cluster 2: Centered at [5,5]
        c2 = np.random.randn(100, 2) + [5, 5]
        # Cluster 3: Centered at [-5,5]
        c3 = np.random.randn(100, 2) + [-5, 5]

        self.embeddings = np.vstack([c1, c2, c3])
        self.df = pd.DataFrame(
            {
                "id": range(n_samples),
                "text": [f"doc_{i}" for i in range(n_samples)],
                "value": np.random.randn(n_samples),
            }
        )

    def test_fit_with_numeric_arrays(self):
        """Test fitting with pre-computed numeric embeddings."""
        sampler = VectorStratifiedSampler(n_clusters=3, random_state=42)
        sampler.fit(self.embeddings)

        assert sampler.labels_ is not None
        assert len(sampler.labels_) == 300
        assert len(np.unique(sampler.labels_)) == 3

    def test_fit_with_dataframe_and_embedding_func(self):
        """Test fitting with DataFrame and custom embedding function."""

        # Mock embedding function that returns random vectors
        def mock_embed(texts):
            return np.random.randn(len(texts), 5)

        sampler = VectorStratifiedSampler(
            n_clusters=3, embedding_func=mock_embed, random_state=42
        )
        sampler.fit(self.df, embedding_column="text")

        assert sampler.embeddings_.shape == (300, 5)
        assert sampler.labels_ is not None

    def test_get_representative_samples_int(self):
        """Test sampling with absolute integer size."""
        sampler = VectorStratifiedSampler(n_clusters=3, random_state=42)
        sampler.fit(self.embeddings)

        sample_indices = sampler.get_representative_samples(sample_size=30)

        assert len(sample_indices) == 30
        # Check that all clusters are represented
        labels_of_sample = sampler.labels_[sample_indices]
        assert len(np.unique(labels_of_sample)) == 3

    def test_get_representative_samples_fraction(self):
        """Test sampling with fraction."""
        sampler = VectorStratifiedSampler(n_clusters=3, random_state=42)
        sampler.fit(self.embeddings)

        sample_df = sampler.get_representative_samples(
            sample_size=0.1, original_data=self.df
        )

        assert len(sample_df) == 30  # 10% of 300
        assert isinstance(sample_df, pd.DataFrame)

    def test_min_samples_per_cluster(self):
        """Test that min_samples_per_cluster is enforced."""
        # Create imbalanced data
        np.random.seed(42)
        c1 = np.random.randn(90, 2)
        c2 = np.random.randn(90, 2) + [5, 5]
        c3 = np.random.randn(20, 2) + [-5, 5]  # Small cluster
        embeddings_imbalanced = np.vstack([c1, c2, c3])

        sampler = VectorStratifiedSampler(
            n_clusters=3, random_state=42, min_samples_per_cluster=5
        )
        sampler.fit(embeddings_imbalanced)

        # Request small total sample
        sample_indices = sampler.get_representative_samples(sample_size=15)

        labels_of_sample = sampler.labels_[sample_indices]
        unique, counts = np.unique(labels_of_sample, return_counts=True)

        # Ensure even the smallest cluster has at least 5 samples if possible
        # Note: Proportional allocation might give less if total sample is very small,
        # but our logic enforces min_samples_per_cluster first.
        assert all(c >= 5 for c in counts) or len(sample_indices) < 15

    def test_silhouette_score_calculation(self):
        """Test that silhouette score is calculated during fit."""
        sampler = VectorStratifiedSampler(n_clusters=3, random_state=42)
        sampler.fit(self.embeddings)

        # Well-separated clusters should have high silhouette
        assert sampler._calculate_silhouette() > 0.5

    def test_error_on_sample_before_fit(self):
        """Test error handling when sampling before fitting."""
        sampler = VectorStratifiedSampler(n_clusters=3)
        with pytest.raises(RuntimeError):
            sampler.get_representative_samples(10)

    def test_strata_statistics(self):
        """Test retrieval of strata statistics."""
        sampler = VectorStratifiedSampler(n_clusters=3, random_state=42)
        sampler.fit(self.embeddings)

        stats = sampler.get_strata_statistics()
        assert len(stats) == 3
        assert "size" in stats.columns
        assert stats["size"].sum() == 300

    def test_nan_handling_in_embeddings(self):
        """Test that NaNs in embeddings are handled."""
        embeddings_with_nan = self.embeddings.copy()
        embeddings_with_nan[0, 0] = np.nan

        sampler = VectorStratifiedSampler(n_clusters=3, random_state=42)
        # Should not raise
        sampler.fit(embeddings_with_nan)
        assert not np.isnan(sampler.embeddings_).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
