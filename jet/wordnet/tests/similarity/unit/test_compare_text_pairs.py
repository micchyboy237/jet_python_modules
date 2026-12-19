"""Unit tests for compare_text_pairs function."""

import pytest
from unittest.mock import patch
from jet.wordnet.similarity import compare_text_pairs


class TestCompareTextPairs:
    """Tests for pairwise text comparison."""

    @patch('jet.wordnet.similarity.get_similar_texts')
    def test_builds_similarity_map(self, mock_similar):
        """Test that similarity map is built correctly."""
        mock_similar.return_value = [
            {"text1": "t1", "text2": "t2", "score": 0.8},
            {"text1": "t2", "text2": "t3", "score": 0.75},
        ]

        result = compare_text_pairs(["t1", "t2", "t3"])

        assert len(result) == 3
        # Find t1's entry
        t1_entry = next(r for r in result if r['text'] == "t1")
        assert "t2" in t1_entry['similar']

    @patch('jet.wordnet.similarity.get_similar_texts')
    def test_bidirectional_mapping(self, mock_similar):
        """Test that mapping is bidirectional."""
        mock_similar.return_value = [
            {"text1": "t1", "text2": "t2", "score": 0.8},
        ]

        result = compare_text_pairs(["t1", "t2"])

        t1_entry = next(r for r in result if r['text'] == "t1")
        t2_entry = next(r for r in result if r['text'] == "t2")

        assert "t2" in t1_entry['similar']
        assert "t1" in t2_entry['similar']

    def test_empty_list(self):
        """Test with empty list."""
        result = compare_text_pairs([])

        assert result == []
