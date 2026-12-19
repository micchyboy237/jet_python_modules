"""Unit tests for sentence_similarity function."""

import pytest
import numpy as np
from unittest.mock import patch
from jet.wordnet.similarity import sentence_similarity


class TestSentenceSimilarity:
    """Tests for sentence similarity calculation."""

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_single_comparison(self, mock_cosine, mock_embed):
        """Test similarity between base and one sentence."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],  # base
            [0.3, 0.4],  # compare
        ])
        mock_cosine.return_value = np.array([[0.85]])

        result = sentence_similarity("base", "compare")

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == 0.85

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_multiple_comparisons(self, mock_cosine, mock_embed):
        """Test similarity between base and multiple sentences."""
        mock_embed.return_value = np.array([
            [0.1, 0.2],  # base
            [0.3, 0.4],  # comp1
            [0.5, 0.6],  # comp2
        ])
        mock_cosine.return_value = np.array([[0.85, 0.92]])

        result = sentence_similarity("base", ["comp1", "comp2"])

        assert len(result) == 2
        assert result == [0.85, 0.92]

    @patch('jet.wordnet.similarity._embed_texts')
    def test_empty_comparisons(self, mock_embed):
        """Test with empty comparison list."""
        result = sentence_similarity("base", [])

        assert result == []
        mock_embed.assert_not_called()

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_string_input_converted_to_list(self, mock_cosine, mock_embed):
        """Test that string input is converted to list."""
        mock_embed.return_value = np.array([[0.1], [0.2]])
        mock_cosine.return_value = np.array([[0.75]])

        result = sentence_similarity("base", "single")

        assert len(result) == 1

    @patch('jet.wordnet.similarity._embed_texts')
    @patch('jet.wordnet.similarity._compute_cosine_similarity_matrix')
    def test_model_name_passed_through(self, mock_cosine, mock_embed):
        """Test that model_name parameter is passed correctly."""
        mock_embed.return_value = np.array([[0.1], [0.2]])
        mock_cosine.return_value = np.array([[0.75]])

        sentence_similarity("base", "test", model_name="all-minilm-l12")

        call_kwargs = mock_embed.call_args[1]
        assert call_kwargs['model_name'] == "all-minilm-l12"
