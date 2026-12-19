"""Live integration tests for compute_info."""

import pytest
from jet.wordnet.similarity import compute_info, query_similarity_scores


@pytest.mark.integration
class TestComputeInfoLive:
    """Live tests for statistics computation."""

    def test_compute_stats_from_real_results(self, sample_texts):
        """Test computing stats from real query results."""
        query = "programming"
        results = query_similarity_scores(query, sample_texts)

        stats = compute_info(results)

        assert stats['num_results'] == len(results)
        assert stats['top_score'] >= 0
        assert stats['avg_top_score'] >= 0
        assert stats['median_score'] >= 0

    def test_word_statistics(self, sample_texts):
        """Test word count and diversity statistics."""
        query = "test"
        results = query_similarity_scores(query, sample_texts)

        stats = compute_info(results)

        assert stats['avg_word_count'] > 0
        assert 0 <= stats['word_diversity'] <= 1

    def test_top_n_parameter(self, sample_texts):
        """Test top_n parameter."""
        query = "programming"
        results = query_similarity_scores(query, sample_texts)

        stats_full = compute_info(results, top_n=len(results))
        stats_top2 = compute_info(results, top_n=2)

        if len(results) > 2:
            # Top 2 average should be >= full average
            assert stats_top2['avg_top_score'] >= stats_full['avg_top_score']

    def test_empty_results(self):
        """Test with empty results."""
        stats = compute_info([])

        assert stats['num_results'] == 0
        assert stats['top_score'] == 0.0
