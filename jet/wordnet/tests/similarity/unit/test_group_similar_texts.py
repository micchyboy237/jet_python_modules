"""Unit tests for group_similar_texts function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import group_similar_texts


class TestGroupSimilarTexts:
    """Tests for text clustering with labels."""

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_creates_clusters(self, mock_cosine, mock_embed):
        """Test that clusters are created."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.11, 0.21],
            [0.9, 0.8],
        ])
        mock_cosine.return_value = np.array([
            [1.0, 0.95, 0.2],
            [0.95, 1.0, 0.15],
            [0.2, 0.15, 1.0],
        ])

        result = group_similar_texts(["t1", "t2", "t3"], threshold=0.7)

        assert len(result) == 2
        # Check structure
        assert 'label' in result[0]
        assert 'texts' in result[0]

    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_uses_provided_embeddings(self, mock_cosine):
        """Test that provided embeddings are used."""
        custom_embeddings = np.array([[0.1, 0.2], [0.3, 0.4]])
        mock_cosine.return_value = np.eye(2)

        with patch('jet.wordnet.similarity._embed_texts') as mock_embed:
            group_similar_texts(["t1", "t2"], embeddings=custom_embeddings)

        mock_embed.assert_not_called()

    def test_empty_texts(self):
        """Test with empty text list."""
        result = group_similar_texts([])

        assert result == []

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_cluster_labels_sequential(self, mock_cosine, mock_embed):
        """Test that cluster labels are sequential."""
        mock_embed.return_value = np.array([[0.1], [0.9], [0.11]])
        mock_cosine.return_value = np.array([
            [1.0, 0.2, 0.95],
            [0.2, 1.0, 0.15],
            [0.95, 0.15, 1.0],
        ])

        result = group_similar_texts(["t1", "t2", "t3"], threshold=0.7)

        labels = [r['label'] for r in result]
        assert labels == sorted(labels)
