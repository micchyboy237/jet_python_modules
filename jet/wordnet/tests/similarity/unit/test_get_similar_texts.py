"""Unit tests for get_similar_texts and get_different_texts functions."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import get_similar_texts, get_different_texts


class TestGetSimilarTexts:
    """Tests for finding similar text pairs."""

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_finds_similar_pairs(self, mock_cosine, mock_embed):
        """Test that similar pairs are found."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.11, 0.21],
            [0.9, 0.8],
        ])
        mock_cosine.return_value = np.array([
            [1.0, 0.95, 0.3],
            [0.95, 1.0, 0.25],
            [0.3, 0.25, 1.0],
        ])

        result = get_similar_texts(["t1", "t2", "t3"], threshold=0.7)

        assert len(result) == 1  # Only t1-t2 pair above threshold
        assert result[0]['text1'] in ["t1", "t2"]
        assert result[0]['text2'] in ["t1", "t2"]
        assert result[0]['score'] >= 0.7

    def test_empty_list(self):
        """Test with empty list."""
        result = get_similar_texts([])

        assert result == []

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_no_pairs_above_threshold(self, mock_cosine, mock_embed):
        """Test when no pairs exceed threshold."""
        mock_embed.return_value = np.array([[0.1], [0.9]])
        mock_cosine.return_value = np.array([
            [1.0, 0.2],
            [0.2, 1.0],
        ])

        result = get_similar_texts(["t1", "t2"], threshold=0.7)

        assert result == []


class TestGetDifferentTexts:
    """Tests for finding different text pairs."""

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_finds_different_pairs(self, mock_cosine, mock_embed):
        """Test that different pairs are found."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.9, 0.8],
        ])
        mock_cosine.return_value = np.array([
            [1.0, 0.3],
            [0.3, 1.0],
        ])

        result = get_different_texts(["t1", "t2"], threshold=0.7)

        assert len(result) == 1
        assert result[0]['score'] < 0.7

    def test_empty_list(self):
        """Test with empty list."""
        result = get_different_texts([])

        assert result == []
