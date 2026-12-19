"""Live integration tests for search_similarities."""

import pytest
from jet.wordnet.similarity import search_similarities


@pytest.mark.integration
class TestSearchSimilaritiesLive:
    """Live tests for similarity search."""

    def test_basic_search(self, sample_texts):
        """Test basic similarity search."""
        query = "programming"

        results = search_similarities(query, sample_texts)

        assert len(results) > 0
        assert 'text' in results[0]
        assert 'score' in results[0]

    def test_threshold_filtering(self, sample_texts):
        """Test threshold filtering."""
        query = "programming"

        results = search_similarities(query, sample_texts, threshold=0.6)

        for result in results:
            assert result['score'] >= 0.6

    def test_top_n_limit(self, sample_texts):
        """Test top_n limit."""
        query = "test"

        results = search_similarities(query, sample_texts, top_n=2)

        assert len(results) <= 2

    def test_different_models(self, sample_texts):
        """Test with different models."""
        query = "programming"

        results_nomic = search_similarities(query, sample_texts, model_name="nomic-v2-moe")
        results_minilm = search_similarities(query, sample_texts, model_name="all-minilm-l12")

        assert len(results_nomic) > 0
        assert len(results_minilm) > 0

    def test_sorted_results(self, sample_texts):
        """Test results are sorted by score."""
        query = "test"

        results = search_similarities(query, sample_texts)

        scores = [r['score'] for r in results]
        assert scores == sorted(scores, reverse=True)
