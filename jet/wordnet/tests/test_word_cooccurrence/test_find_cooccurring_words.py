"""Tests for find_cooccurring_words function (enhanced API)."""

import pytest
from jet.wordnet.word_cooccurrence import find_cooccurring_words


class TestFindCooccurringNgrams:
    """Test suite for find_cooccurring_words function."""

    def test_basic_pairs(self, documents_for_cooccurrence):
        """Test basic pair co-occurrence (max_cooccurrence_size=2)."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=2,
            ngram_range=(1, 1),
            max_cooccurrence_size=2,
        )
        assert isinstance(results, list)
        assert len(results) > 0
        if results:
            item = results[0]
            assert "ngrams" in item
            assert "count" in item
            assert "total_tokens" in item
            assert "max_ngram_length" in item
            assert "document_ids" in item

    def test_triplets(self, documents_for_cooccurrence):
        """Test triplet co-occurrence (max_cooccurrence_size=3)."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=2,
            ngram_range=(1, 1),
            max_cooccurrence_size=3,
        )
        assert isinstance(results, list)
        triplets = [r for r in results if len(r["ngrams"]) == 3]
        assert len(triplets) > 0

    def test_quadruplets(self, documents_for_quadruplets):
        """Test quadruplet co-occurrence (max_cooccurrence_size=4)."""
        results = find_cooccurring_words(
            documents_for_quadruplets,
            min_docs=2,
            ngram_range=(1, 1),
            max_cooccurrence_size=4,
        )
        assert isinstance(results, list)
        quadruplets = [r for r in results if len(r["ngrams"]) == 4]
        assert len(quadruplets) > 0, (
            f"Expected quadruplets but got none. Results: {results}"
        )

    def test_max_cooccurrence_size_validation(self):
        """Test validation of max_cooccurrence_size parameter."""
        with pytest.raises(ValueError, match="max_cooccurrence_size must be >= 2"):
            find_cooccurring_words(["test"], max_cooccurrence_size=1)

    def test_empty_documents(self, empty_documents):
        """Test with empty document list."""
        results = find_cooccurring_words(
            empty_documents, min_docs=1, max_cooccurrence_size=2
        )
        assert results == []

    def test_return_type_structure(self, sample_documents) -> None:
        """Test that return items have correct structure including percentage."""
        results = find_cooccurring_words(
            sample_documents, min_docs=1, max_cooccurrence_size=2
        )
        assert isinstance(results, list)
        if results:
            item = results[0]
            assert "ngrams" in item
            assert "count" in item
            assert "percentage" in item
            assert "total_tokens" in item
            assert "max_ngram_length" in item
            assert "document_ids" in item
            assert isinstance(item["ngrams"], list)
            assert isinstance(item["count"], int)
            assert isinstance(item["percentage"], float)
            assert isinstance(item["total_tokens"], int)
            assert isinstance(item["max_ngram_length"], int)
            assert 0.0 <= item["percentage"] <= 100.0

    def test_track_document_ids_enabled(self, documents_for_cooccurrence):
        """Test tracking of document IDs."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=2,
            max_cooccurrence_size=2,
            track_document_ids=True,
        )
        for item in results:
            assert item["document_ids"] is not None
            assert isinstance(item["document_ids"], list)
            assert len(item["document_ids"]) >= 2
            for doc_id in item["document_ids"]:
                assert 0 <= doc_id < len(documents_for_cooccurrence)

    def test_track_document_ids_disabled(self, sample_documents):
        """Test with document ID tracking disabled."""
        results = find_cooccurring_words(
            sample_documents,
            min_docs=2,
            max_cooccurrence_size=2,
            track_document_ids=False,
        )
        for item in results:
            assert item["document_ids"] is None

    def test_total_tokens_calculation(self):
        """Test correct calculation of total_tokens."""
        docs = ["dogs cats birds"]
        results = find_cooccurring_words(
            docs, min_docs=1, ngram_range=(1, 1), max_cooccurrence_size=2
        )
        for item in results:
            assert item["total_tokens"] == len(item["ngrams"])

    def test_max_ngram_length_calculation(self):
        """Test correct calculation of max_ngram_length."""
        docs = ["big dogs small cats"]
        results = find_cooccurring_words(
            docs, min_docs=1, ngram_range=(1, 2), max_cooccurrence_size=2
        )
        for item in results:
            assert item["max_ngram_length"] >= 1

    def test_sorting_order(self, documents_for_cooccurrence):
        """Test that results are properly sorted."""
        results = find_cooccurring_words(
            documents_for_cooccurrence, min_docs=2, max_cooccurrence_size=2
        )
        if len(results) > 1:
            for i in range(len(results) - 1):
                current = results[i]
                next_item = results[i + 1]
                assert current["count"] >= next_item["count"]

    def test_prune_subspans_multi(self):
        """Test subspan pruning with multiple n-grams."""
        docs = ["big dogs small cats", "big dogs fast birds", "big dogs quick rabbits"]
        results_with_pruning = find_cooccurring_words(
            docs,
            min_docs=2,
            ngram_range=(1, 2),
            max_cooccurrence_size=3,
            prune_subspans=True,
        )
        results_without_pruning = find_cooccurring_words(
            docs,
            min_docs=2,
            ngram_range=(1, 2),
            max_cooccurrence_size=3,
            prune_subspans=False,
        )
        assert len(results_with_pruning) <= len(results_without_pruning)

    def test_mixed_ngram_sizes(self, sample_documents):
        """Test with mixed n-gram sizes."""
        results = find_cooccurring_words(
            sample_documents, min_docs=2, ngram_range=(1, 2), max_cooccurrence_size=2
        )
        assert isinstance(results, list)
        has_unigram_pair = any(
            all(len(n.split()) == 1 for n in item["ngrams"]) for item in results
        )
        has_bigram_pair = any(
            all(len(n.split()) == 2 for n in item["ngrams"]) for item in results
        )
        has_mixed = any(
            any(len(n.split()) == 1 for n in item["ngrams"])
            and any(len(n.split()) == 2 for n in item["ngrams"])
            for item in results
        )
        assert has_unigram_pair or has_bigram_pair or has_mixed

    def test_high_min_docs(self, documents_for_cooccurrence):
        """Test with high min_docs threshold."""
        results = find_cooccurring_words(
            documents_for_cooccurrence, min_docs=10, max_cooccurrence_size=2
        )
        assert len(results) == 0 or all(item["count"] >= 10 for item in results)

    def test_backward_compatibility_with_pairs(self, sample_documents):
        """Test that max_cooccurrence_size=2 behaves like legacy function."""
        enhanced_results = find_cooccurring_words(
            sample_documents,
            min_docs=2,
            max_cooccurrence_size=2,
            track_document_ids=False,
        )
        for item in enhanced_results:
            assert len(item["ngrams"]) == 2

    def test_large_max_cooccurrence(self, documents_for_quadruplets):
        """Test with large max_cooccurrence_size."""
        results = find_cooccurring_words(
            documents_for_quadruplets,
            min_docs=2,
            max_cooccurrence_size=10,
            ngram_range=(1, 1),
        )
        assert isinstance(results, list)

    def test_ngram_range_bigrams_only(self, sample_documents):
        """Test with bigrams only."""
        results = find_cooccurring_words(
            sample_documents, min_docs=2, ngram_range=(2, 2), max_cooccurrence_size=2
        )
        assert isinstance(results, list)
        for item in results:
            for ngram in item["ngrams"]:
                assert len(ngram.split()) == 2

    def test_document_ids_are_sorted(self, documents_for_cooccurrence):
        """Test that document IDs are sorted."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=2,
            max_cooccurrence_size=2,
            track_document_ids=True,
        )
        for item in results:
            if item["document_ids"]:
                assert item["document_ids"] == sorted(item["document_ids"])

    def test_no_duplicate_ngrams_in_item(self, sample_documents):
        """Test that no item contains duplicate n-grams."""
        results = find_cooccurring_words(
            sample_documents, min_docs=2, max_cooccurrence_size=3
        )
        for item in results:
            ngrams = item["ngrams"]
            assert len(ngrams) == len(set(ngrams)), f"Duplicate ngrams found: {ngrams}"

    def test_percentage_calculation(self, documents_for_cooccurrence) -> None:
        """Test that percentage is calculated correctly based on total documents."""
        total_docs = len(documents_for_cooccurrence)
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=2,
            track_document_ids=True,
        )
        assert len(results) > 0
        for item in results:
            count = item["count"]
            percentage = item["percentage"]
            expected_pct = round((count / total_docs) * 100, 2)
            assert percentage == expected_pct, (
                f"Expected {expected_pct}% for count {count} in {total_docs} docs, "
                f"got {percentage}%"
            )

    def test_percentage_with_single_document(self, single_document) -> None:
        """Test percentage calculation when there is only one document."""
        results = find_cooccurring_words(
            single_document, min_docs=1, max_cooccurrence_size=2
        )
        if results:
            for item in results:
                assert item["percentage"] == 100.0
                assert item["count"] == 1

    def test_hyphenated_words_cooccurrence(self, documents_with_hyphens):
        """Test that hyphenated words co-occur as single units."""
        results = find_cooccurring_words(
            documents_with_hyphens,
            min_docs=2,
            ngram_range=(1, 1),
            max_cooccurrence_size=2,
        )
        # Check if 'mother-in-law' appears as a single ngram in any result
        found_hyphenated = False
        for item in results:
            if "mother-in-law" in item["ngrams"]:
                found_hyphenated = True
                break
        assert found_hyphenated, (
            "Hyphenated word 'mother-in-law' was not found as a single unit in co-occurrences"
        )
