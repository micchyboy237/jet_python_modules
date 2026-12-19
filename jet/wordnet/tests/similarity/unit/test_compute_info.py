"""Unit tests for compute_info function."""

import pytest
from jet.wordnet.similarity import compute_info


class TestComputeInfo:
    """Tests for statistics computation."""

    def test_basic_stats(self):
        """Test basic statistics calculation."""
        results = [
            {"text": "short", "score": 0.9, "index": 0, "id": None},
            {"text": "medium length text", "score": 0.8, "index": 1, "id": None},
            {"text": "this is a longer text with more words", "score": 0.7, "index": 2, "id": None},
        ]

        stats = compute_info(results, top_n=2)

        assert stats['top_score'] == 0.9
        assert stats['num_results'] == 3
        assert 'avg_top_score' in stats
        assert 'median_score' in stats

    def test_empty_results(self):
        """Test with empty results."""
        stats = compute_info([])

        assert stats['top_score'] == 0.0
        assert stats['num_results'] == 0
        assert stats['avg_word_count'] == 0.0

    def test_top_n_limit(self):
        """Test that top_n limits average calculation."""
        results = [
            {"text": "t1", "score": 1.0, "index": 0, "id": None},
            {"text": "t2", "score": 0.9, "index": 1, "id": None},
            {"text": "t3", "score": 0.8, "index": 2, "id": None},
        ]

        stats = compute_info(results, top_n=2)

        # avg_top_score should be average of top 2: (1.0 + 0.9) / 2 = 0.95
        assert stats['avg_top_score'] == pytest.approx(0.95)

    def test_word_count_calculation(self):
        """Test word count calculation."""
        results = [
            {"text": "one two", "score": 0.9, "index": 0, "id": None},
            {"text": "three four five", "score": 0.8, "index": 1, "id": None},
        ]

        stats = compute_info(results)

        # Total words: 2 + 3 = 5, avg: 5/2 = 2.5
        assert stats['avg_word_count'] == pytest.approx(2.5)

    def test_word_diversity(self):
        """Test word diversity calculation."""
        results = [
            {"text": "hello world", "score": 0.9, "index": 0, "id": None},
            {"text": "hello earth", "score": 0.8, "index": 1, "id": None},
        ]

        stats = compute_info(results)

        # Unique words: hello, world, earth = 3
        # Total words: 4
        # Diversity: 3/4 = 0.75
        assert stats['word_diversity'] == pytest.approx(0.75)

    def test_median_score(self):
        """Test median score calculation."""
        results = [
            {"text": "t1", "score": 0.5, "index": 0, "id": None},
            {"text": "t2", "score": 0.7, "index": 1, "id": None},
            {"text": "t3", "score": 0.9, "index": 2, "id": None},
        ]

        stats = compute_info(results)

        assert stats['median_score'] == pytest.approx(0.7)
