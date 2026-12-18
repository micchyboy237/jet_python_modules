"""Tests for find_cooccurring_words function (legacy API)."""

import pytest
from jet.wordnet.ngram_cooccurrence import find_cooccurring_words


class TestFindCooccurringWords:
    """Test suite for find_cooccurring_words function."""

    def test_basic_cooccurrence(self, documents_for_cooccurrence):
        """Test basic co-occurrence detection."""
        results = find_cooccurring_words(
            documents_for_cooccurrence, min_docs=2, ngram_range=(1, 1)
        )

        assert isinstance(results, list)
        assert len(results) > 0

        # Each result should be a tuple of (ngram1, ngram2, count)
        for item in results:
            assert isinstance(item, tuple)
            assert len(item) == 3
            assert isinstance(item[0], str)
            assert isinstance(item[1], str)
            assert isinstance(item[2], int)

    def test_min_docs_filter(self, documents_for_cooccurrence):
        """Test min_docs filtering."""
        # With min_docs=5, only pairs in all documents should appear
        results = find_cooccurring_words(
            documents_for_cooccurrence, min_docs=5, ngram_range=(1, 1)
        )

        # All results should have count >= 5
        for _, _, count in results:
            assert count >= 5

    def test_empty_documents(self, empty_documents):
        """Test with empty document list."""
        results = find_cooccurring_words(empty_documents, min_docs=1)
        assert results == []

    def test_single_document(self, single_document):
        """Test with single document and min_docs=1."""
        results = find_cooccurring_words(
            single_document, min_docs=1, ngram_range=(1, 1)
        )

        # Should find co-occurring words within the single document
        assert isinstance(results, list)

    def test_min_docs_greater_than_docs(self):
        """Test when min_docs is greater than number of documents."""
        docs = ["hello world", "foo bar"]
        results = find_cooccurring_words(docs, min_docs=5)
        assert results == []

    def test_invalid_min_docs(self):
        """Test with invalid min_docs value."""
        with pytest.raises(ValueError, match="min_docs must be >= 1"):
            find_cooccurring_words(["test"], min_docs=0)

    def test_bigrams_cooccurrence(self, sample_documents):
        """Test co-occurrence with bigrams."""
        results = find_cooccurring_words(
            sample_documents, min_docs=2, ngram_range=(2, 2)
        )

        assert isinstance(results, list)
        # Results should contain bigram pairs
        for ngram1, ngram2, count in results:
            # Each ngram should be a bigram (contain one space)
            assert " " in ngram1 or len(ngram1.split()) == 2
            assert " " in ngram2 or len(ngram2.split()) == 2

    def test_mixed_ngrams_cooccurrence(self, sample_documents):
        """Test co-occurrence with mixed unigrams and bigrams."""
        results = find_cooccurring_words(
            sample_documents, min_docs=2, ngram_range=(1, 2)
        )

        assert isinstance(results, list)
        assert len(results) > 0

    def test_results_sorted_by_count(self, documents_for_cooccurrence):
        """Test that results are sorted by count (descending)."""
        results = find_cooccurring_words(
            documents_for_cooccurrence, min_docs=2, ngram_range=(1, 1)
        )

        if len(results) > 1:
            counts = [count for _, _, count in results]
            # Should be in descending order
            assert counts == sorted(counts, reverse=True)

    def test_prune_subspans_enabled(self):
        """Test subspan pruning is enabled by default."""
        docs = ["hello world test", "hello world foo", "hello world bar"]

        results_with_pruning = find_cooccurring_words(
            docs, min_docs=2, ngram_range=(1, 2), prune_subspans=True
        )

        results_without_pruning = find_cooccurring_words(
            docs, min_docs=2, ngram_range=(1, 2), prune_subspans=False
        )

        # With pruning should have fewer or equal results
        assert len(results_with_pruning) <= len(results_without_pruning)

    def test_return_type_format(self, sample_documents):
        """Test that return type matches expected format."""
        results = find_cooccurring_words(sample_documents, min_docs=2)

        for item in results:
            assert isinstance(item, tuple)
            assert len(item) == 3

            ngram1, ngram2, count = item
            assert isinstance(ngram1, str)
            assert isinstance(ngram2, str)
            assert isinstance(count, int)
            assert count >= 2

    def test_no_self_cooccurrence(self, sample_documents):
        """Test that an n-gram doesn't co-occur with itself."""
        results = find_cooccurring_words(sample_documents, min_docs=2)

        for ngram1, ngram2, _ in results:
            assert ngram1 != ngram2

    def test_batch_size_parameter(self, sample_documents):
        """Test that batch_size parameter works."""
        results_small_batch = find_cooccurring_words(
            sample_documents, min_docs=2, batch_size=2
        )

        results_large_batch = find_cooccurring_words(
            sample_documents, min_docs=2, batch_size=100
        )

        # Results should be the same regardless of batch size
        assert len(results_small_batch) == len(results_large_batch)

    def test_documents_with_none(self):
        """Test handling of None in document list."""
        docs = ["hello world", None, "foo bar"]
        results = find_cooccurring_words(docs, min_docs=1)
        assert isinstance(results, list)
