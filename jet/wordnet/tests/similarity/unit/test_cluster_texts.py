"""Unit tests for cluster_texts function."""

from jet.wordnet.similarity import cluster_texts


class TestClusterTexts:
    """Tests for generic text clustering."""

    def test_clusters_with_embed_fn(self):
        """Test clustering with provided embedding function."""
        texts = ["t1", "t2", "t3"]

        # Mock embed function returns 2D embeddings
        def mock_embed(texts):
            return [
                [0.1, 0.2],
                [0.11, 0.21],
                [0.9, 0.8],
            ]

        result = cluster_texts(texts, mock_embed, min_similarity=0.7)

        assert isinstance(result, dict)
        assert len(result) > 0
        # All texts should be assigned to some cluster
        all_clustered = [t for cluster in result.values() for t in cluster]
        assert set(all_clustered) == set(texts)

    def test_empty_texts(self):
        """Test with empty text list."""
        result = cluster_texts([], lambda x: [])

        assert result == {}

    def test_num_clusters_parameter_accepted(self):
        """Test that num_clusters parameter is accepted."""
        texts = ["t1", "t2"]

        def mock_embed(texts):
            return [[0.1], [0.2]]

        # Should not raise error
        result = cluster_texts(texts, mock_embed, num_clusters=2)

        assert isinstance(result, dict)
