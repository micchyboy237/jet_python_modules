"""Live integration tests for query_similarity_scores."""

import pytest
from jet.wordnet.similarity import query_similarity_scores


@pytest.mark.integration
class TestQuerySimilarityScoresLive:
    """Live tests for query similarity scoring."""

    def test_basic_query(self, sample_texts):
        """Test basic query against texts."""
        query = "programming languages"

        results = query_similarity_scores(query, sample_texts)

        assert len(results) > 0
        assert 'text' in results[0]
        assert 'score' in results[0]
        assert 'index' in results[0]

    def test_threshold_filtering(self, sample_texts):
        """Test threshold filtering works."""
        query = "programming"

        results = query_similarity_scores(query, sample_texts, threshold=0.5)

        for result in results:
            assert result['score'] >= 0.5

    def test_multiple_queries(self, sample_texts):
        """Test multiple queries."""
        queries = ["Python", "weather"]

        results = query_similarity_scores(queries, sample_texts)

        # Should have results for both queries
        assert len(results) > 0

    def test_with_ids(self, sample_texts):
        """Test that IDs are preserved."""
        query = "test"
        ids = [f"id_{i}" for i in range(len(sample_texts))]

        results = query_similarity_scores(query, sample_texts, ids=ids)

        for result in results:
            assert result['id'] is not None

    def test_multi_model_fusion(self, sample_texts):
        """Test fusion of multiple models."""
        query = "programming"

        results = query_similarity_scores(
            query,
            sample_texts,
            model=["nomic-v2-moe", "all-minilm-l12"],
            fuse_method="average"
        )

        assert len(results) > 0
        # Scores should be reasonable
        assert all(0 <= r['score'] <= 1 for r in results)

    def test_dot_product_metric(self, sample_texts):
        """Test dot product metric."""
        query = "test"

        results = query_similarity_scores(query, sample_texts, metrics="dot")

        assert len(results) > 0

    def test_euclidean_metric(self, sample_texts):
        """Test euclidean metric."""
        query = "test"

        results = query_similarity_scores(query, sample_texts, metrics="euclidean")

        assert len(results) > 0

    def test_sorted_by_score(self, sample_texts):
        """Test results are sorted by score."""
        query = "programming"

        results = query_similarity_scores(query, sample_texts)

        scores = [r['score'] for r in results]
        assert scores == sorted(scores, reverse=True)
