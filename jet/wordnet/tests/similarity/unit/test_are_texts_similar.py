"""Unit tests for are_texts_similar function."""

import pytest
from unittest.mock import patch
from jet.wordnet.similarity import are_texts_similar


class TestAreTextsSimilar:
    """Tests for binary similarity check."""

    @patch('jet.wordnet.similarity.sentence_similarity')
    def test_similar_texts(self, mock_sent_sim):
        """Test that similar texts return True."""
        mock_sent_sim.return_value = [0.85]

        result = are_texts_similar("text1", "text2", threshold=0.7)

        assert result is True

    @patch('jet.wordnet.similarity.sentence_similarity')
    def test_dissimilar_texts(self, mock_sent_sim):
        """Test that dissimilar texts return False."""
        mock_sent_sim.return_value = [0.5]

        result = are_texts_similar("text1", "text2", threshold=0.7)

        assert result is False

    @patch('jet.wordnet.similarity.sentence_similarity')
    def test_at_threshold(self, mock_sent_sim):
        """Test text at threshold returns True."""
        mock_sent_sim.return_value = [0.7]

        result = are_texts_similar("t1", "t2", threshold=0.7)

        assert result is True

    @patch('jet.wordnet.similarity.sentence_similarity')
    def test_model_name_passed(self, mock_sent_sim):
        """Test that model_name is passed through."""
        mock_sent_sim.return_value = [0.8]

        are_texts_similar("t1", "t2", model_name="all-minilm-l12")

        call_kwargs = mock_sent_sim.call_args[1]
        assert call_kwargs['model_name'] == "all-minilm-l12"
