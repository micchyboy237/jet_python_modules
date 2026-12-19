"""Unit tests for filter_low_similarity_clusters function."""

import pytest
import numpy as np
from jet.wordnet.similarity import filter_low_similarity_clusters


class TestFilterLowSimilarityClusters:
    """Tests for filtering low-quality clusters."""

    def test_filters_low_similarity_cluster(self):
        """Test that low similarity clusters are removed."""
        cluster_texts = {
            0: ["very different text 1", "completely unrelated text 2"],
            1: ["similar text a", "similar text b"],
        }

        def mock_embed(texts):
            # Return very different embeddings for cluster 0
            if "different" in texts[0]:
                # Very different embeddings (orthogonal)
                return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            else:
                # Very similar embeddings
                return [[0.5, 0.5, 0.5], [0.51, 0.51, 0.51]]

        result = filter_low_similarity_clusters(cluster_texts, mock_embed, min_similarity=0.7)

        # Cluster 0 should be filtered out (very different embeddings)
        assert 0 not in result
        assert 1 in result

    def test_keeps_high_similarity_cluster(self):
        """Test that high similarity clusters are kept."""
        cluster_texts = {
            0: ["similar a", "similar b"],
        }

        def mock_embed(texts):
            return [[0.5, 0.5], [0.51, 0.51]]

        result = filter_low_similarity_clusters(cluster_texts, mock_embed, min_similarity=0.7)

        assert 0 in result

    def test_keeps_single_text_clusters(self):
        """Test that single-text clusters are always kept."""
        cluster_texts = {
            0: ["single"],
        }

        def mock_embed(texts):
            return [[0.1]]

        result = filter_low_similarity_clusters(cluster_texts, mock_embed, min_similarity=0.9)

        assert 0 in result

    def test_empty_clusters(self):
        """Test with empty cluster dict."""
        result = filter_low_similarity_clusters({}, lambda x: [], 0.5)

        assert result == {}
