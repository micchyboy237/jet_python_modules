"""Unit tests for find_most_similar_texts function."""

import pytest
from jet.wordnet.similarity import find_most_similar_texts


class TestFindMostSimilarTexts:
    """Tests for finding most similar texts per item."""

    def test_finds_similar_for_each_text(self):
        """Test that similar texts are found for each input."""
        texts = ["hello world", "hello earth", "goodbye"]

        def mock_embed(texts):
            return [
                [0.5, 0.5],   # hello world
                [0.51, 0.51], # hello earth (similar)
                [0.1, 0.1],   # goodbye (different)
            ]

        result = find_most_similar_texts(texts, mock_embed, threshold=0.5)

        assert "hello world" in result
        assert "hello earth" in result
        assert "goodbye" in result

        # hello world should have hello earth as similar
        assert len(result["hello world"]) > 0

    def test_respects_threshold(self):
        """Test that threshold is respected."""
        texts = ["t1", "t2"]

        def mock_embed(texts):
            return [[0.1, 0.2], [0.9, 0.8]]

        result = find_most_similar_texts(texts, mock_embed, threshold=0.9)

        # With high threshold, likely no matches
        for text_sims in result.values():
            for sim in text_sims:
                assert sim['score'] >= 0.9

    def test_empty_texts(self):
        """Test with empty text list."""
        result = find_most_similar_texts([], lambda x: [])

        assert result == {}

    def test_result_structure(self):
        """Test that result has correct structure."""
        texts = ["t1", "t2"]

        def mock_embed(texts):
            return [[0.5, 0.5], [0.51, 0.51]]

        result = find_most_similar_texts(texts, mock_embed)

        for text, sims in result.items():
            assert isinstance(sims, list)
            for sim in sims:
                assert 'text' in sim
                assert 'score' in sim

    def test_num_decimal_rounding(self):
        """Test that scores are rounded correctly."""
        texts = ["t1", "t2"]

        def mock_embed(texts):
            return [[0.5, 0.5], [0.51, 0.51]]

        result = find_most_similar_texts(texts, mock_embed, num_decimal=2)

        for sims in result.values():
            for sim in sims:
                # Check that score has at most 2 decimal places
                score_str = str(sim['score'])
                if '.' in score_str:
                    decimals = len(score_str.split('.')[1])
                    assert decimals <= 2
