"""Unit tests for get_text_groups function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import get_text_groups


class TestGetTextGroups:
    """Tests for text grouping."""

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_groups_similar_texts(self, mock_cosine, mock_embed):
        """Test that similar texts are grouped together."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.11, 0.21],  # similar to first
            [0.9, 0.8],    # different
        ])
        # High similarity between 0 and 1, low with 2
        mock_cosine.return_value = np.array([
            [1.0, 0.95, 0.3],
            [0.95, 1.0, 0.25],
            [0.3, 0.25, 1.0],
        ])

        groups = get_text_groups(["t1", "t2", "t3"], threshold=0.7)

        assert len(groups) == 2
        assert ["t1", "t2"] in groups or ["t2", "t1"] in groups
        assert ["t3"] in groups

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_each_text_in_own_group(self, mock_cosine, mock_embed):
        """Test that dissimilar texts are in separate groups."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.9, 0.8],
        ])
        mock_cosine.return_value = np.array([
            [1.0, 0.2],
            [0.2, 1.0],
        ])

        groups = get_text_groups(["t1", "t2"], threshold=0.7)

        assert len(groups) == 2

    def test_empty_texts(self):
        """Test with empty text list."""
        groups = get_text_groups([])

        assert groups == []

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_all_texts_in_one_group(self, mock_cosine, mock_embed):
        """Test that all similar texts are in one group."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],
            [0.11, 0.21],
            [0.12, 0.22],
        ])
        mock_cosine.return_value = np.ones((3, 3))

        groups = get_text_groups(["t1", "t2", "t3"], threshold=0.7)

        assert len(groups) == 1
        assert len(groups[0]) == 3
