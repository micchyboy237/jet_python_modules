"""Live integration tests for group_similar_headers."""

import pytest
from jet.wordnet.similarity import group_similar_headers


@pytest.mark.integration
class TestGroupSimilarHeadersLive:
    """Live tests for document header grouping."""

    def test_groups_similar_headers(self, sample_documents):
        """Test that similar headers are grouped."""
        groups = group_similar_headers(sample_documents, threshold=0.7)

        assert len(groups) > 0

        for group in groups:
            assert 'headers' in group
            assert 'contents' in group
            assert 'doc_indexes' in group

    def test_preserves_metadata(self, sample_documents):
        """Test that metadata is preserved."""
        groups = group_similar_headers(sample_documents)

        for group in groups:
            assert len(group['headers']) == len(group['contents'])
            assert len(group['headers']) == len(group['source_urls'])

    def test_calculates_statistics(self):
        """Test that statistics are calculated for scored docs."""
        docs = [
            {"header": "h1", "content": "c1", "url": "u1", "score": 0.8},
            {"header": "h1 similar", "content": "c2", "url": "u2", "score": 0.9},
        ]

        groups = group_similar_headers(docs, threshold=0.7)

        if len(groups) > 0 and groups[0]['scores']:
            assert groups[0]['average_score'] is not None
            assert groups[0]['max_score'] is not None

    def test_different_thresholds(self, sample_documents):
        """Test different threshold values."""
        groups_loose = group_similar_headers(sample_documents, threshold=0.5)
        groups_strict = group_similar_headers(sample_documents, threshold=0.9)

        assert len(groups_loose) > 0
        assert len(groups_strict) > 0
