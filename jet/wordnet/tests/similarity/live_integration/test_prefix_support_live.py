"""Live integration tests for prefix support."""

import pytest
from jet.wordnet.similarity import _embed_combined


@pytest.mark.integration
class TestPrefixSupportLive:
    """Live tests for query/document prefix support."""

    def test_query_prefix(self):
        """Test query prefix application."""
        query_embs_no_prefix, _ = _embed_combined(
            query="search query",
            docs=["doc1"],
        )

        query_embs_with_prefix, _ = _embed_combined(
            query="search query",
            docs=["doc1"],
            query_prefix="query: ",
        )

        # Embeddings should be different with prefix
        assert not (query_embs_no_prefix == query_embs_with_prefix).all()

    def test_doc_prefix(self):
        """Test document prefix application."""
        _, doc_embs_no_prefix = _embed_combined(
            query="query",
            docs=["document text"],
        )

        _, doc_embs_with_prefix = _embed_combined(
            query="query",
            docs=["document text"],
            doc_prefix="passage: ",
        )

        # Embeddings should be different with prefix
        assert not (doc_embs_no_prefix == doc_embs_with_prefix).all()

    def test_both_prefixes(self):
        """Test both query and document prefixes."""
        q_emb, d_emb = _embed_combined(
            query="test query",
            docs=["test doc"],
            query_prefix="Q: ",
            doc_prefix="D: ",
        )

        assert q_emb.shape[0] == 1
        assert d_emb.shape[0] == 1
