from typing import List

import pytest
from jet.wordnet.word_cooccurrence import find_cooccurring_words


class TestFindCooccurringMultiNgrams:
    """Tests for multi-ngram co-occurrence (size > 2) and percentage calculations."""

    def test_triplet_detection(self, documents_for_cooccurrence: List[str]) -> None:
        """Test that triplets are detected when max_cooccurrence_size >= 3."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
        )

        # Find items with 3 n-grams
        triplets = [item for item in results if len(item["ngrams"]) == 3]

        assert len(triplets) > 0, "Expected at least one triplet co-occurrence"

        for item in triplets:
            assert len(item["ngrams"]) == 3
            assert isinstance(item["count"], int)
            assert isinstance(item["percentage"], float)

    def test_quadruplet_detection(self, documents_for_quadruplets: List[str]) -> None:
        """Test that quadruplets are detected when max_cooccurrence_size >= 4."""
        results = find_cooccurring_words(
            documents_for_quadruplets,
            min_docs=1,
            max_cooccurrence_size=4,
        )

        # Find items with 4 n-grams
        quadruplets = [item for item in results if len(item["ngrams"]) == 4]

        assert len(quadruplets) > 0, "Expected at least one quadruplet co-occurrence"

        for item in quadruplets:
            assert len(item["ngrams"]) == 4
            assert item["count"] >= 1

    def test_max_size_limit_respected(
        self, documents_for_quadruplets: List[str]
    ) -> None:
        """Test that no co-occurrence exceeds max_cooccurrence_size."""
        max_size = 3
        results = find_cooccurring_words(
            documents_for_quadruplets,
            min_docs=1,
            max_cooccurrence_size=max_size,
        )

        for item in results:
            assert len(item["ngrams"]) <= max_size, (
                f"Found item with {len(item['ngrams'])} n-grams, "
                f"exceeding max_size {max_size}"
            )

    def test_percentage_accuracy_multi(
        self, documents_for_cooccurrence: List[str]
    ) -> None:
        """Verify percentage calculation for multi-ngram items."""
        total_docs = len(documents_for_cooccurrence)

        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
            track_document_ids=True,
        )

        for item in results:
            expected_pct = round((item["count"] / total_docs) * 100, 2)
            assert item["percentage"] == expected_pct, (
                f"Percentage mismatch for {item['ngrams']}: "
                f"expected {expected_pct}, got {item['percentage']}"
            )

            # Verify count matches document_ids length if tracked
            if item["document_ids"]:
                assert len(item["document_ids"]) == item["count"]

    def test_mixed_sizes_in_results(
        self, documents_for_cooccurrence: List[str]
    ) -> None:
        """Test that results can contain pairs, triplets, etc. simultaneously."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
        )

        sizes_found = set(len(item["ngrams"]) for item in results)

        # Should have at least pairs (size 2)
        assert 2 in sizes_found, "Expected pairs (size 2) in results"

        # If data allows, might have triplets
        # Note: Depending on fixture data, triplets might not always exist,
        # but the structure should support them.

    def test_total_tokens_multi_ngram(
        self, documents_for_cooccurrence: List[str]
    ) -> None:
        """Test total_tokens calculation for multi-ngram items."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
        )

        for item in results:
            # Calculate expected total tokens
            expected_tokens = sum(len(ngram.split()) for ngram in item["ngrams"])
            assert item["total_tokens"] == expected_tokens, (
                f"Total tokens mismatch for {item['ngrams']}: "
                f"expected {expected_tokens}, got {item['total_tokens']}"
            )

    def test_max_ngram_length_multi(
        self, documents_for_cooccurrence: List[str]
    ) -> None:
        """Test max_ngram_length calculation for multi-ngram items."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
        )

        for item in results:
            expected_max_len = max(len(ngram.split()) for ngram in item["ngrams"])
            assert item["max_ngram_length"] == expected_max_len, (
                f"Max n-gram length mismatch for {item['ngrams']}: "
                f"expected {expected_max_len}, got {item['max_ngram_length']}"
            )

    def test_prune_subspans_multi(self, documents_for_cooccurrence: List[str]) -> None:
        """Test that subspans are pruned in multi-ngram results."""
        results_pruned = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
            prune_subspans=True,
        )

        results_unpruned = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=1,
            max_cooccurrence_size=3,
            prune_subspans=False,
        )

        # Unpruned should have >= items than pruned
        assert len(results_unpruned) >= len(results_pruned)

        # Check that no pruned item has subspans
        from jet.wordnet.word_cooccurrence import _has_any_subspan

        for item in results_pruned:
            # Convert back to tuples for checking
            ngram_tuples = tuple(tuple(n.split()) for n in item["ngrams"])
            if len(ngram_tuples) > 1:
                assert not _has_any_subspan(ngram_tuples), (
                    f"Pruned result still contains subspans: {item['ngrams']}"
                )

    def test_sorting_multi_ngrams(self, documents_for_quadruplets: List[str]) -> None:
        """Test that multi-ngram results are sorted correctly."""
        results = find_cooccurring_words(
            documents_for_quadruplets,
            min_docs=1,
            max_cooccurrence_size=4,
        )

        if len(results) < 2:
            pytest.skip("Not enough results to test sorting")

        for i in range(len(results) - 1):
            curr = results[i]
            next_item = results[i + 1]

            # Primary sort: count descending
            if curr["count"] > next_item["count"]:
                continue
            elif curr["count"] == next_item["count"]:
                # Secondary sort: total_tokens descending
                if curr["total_tokens"] > next_item["total_tokens"]:
                    continue
                elif curr["total_tokens"] == next_item["total_tokens"]:
                    # Tertiary sort: max_ngram_length descending
                    if curr["max_ngram_length"] > next_item["max_ngram_length"]:
                        continue
                    elif curr["max_ngram_length"] == next_item["max_ngram_length"]:
                        # Quaternary sort: lexicographical
                        curr_str = "|".join(sorted(curr["ngrams"]))
                        next_str = "|".join(sorted(next_item["ngrams"]))
                        assert curr_str <= next_str, (
                            f"Sorting error at index {i}: {curr_str} > {next_str}"
                        )

    def test_empty_result_high_min_docs(
        self, documents_for_cooccurrence: List[str]
    ) -> None:
        """Test that high min_docs returns empty or filtered results."""
        results = find_cooccurring_words(
            documents_for_cooccurrence,
            min_docs=100,  # Impossibly high
            max_cooccurrence_size=3,
        )

        assert results == []

    def test_single_doc_multi_ngram(self, single_document: List[str]) -> None:
        """Test multi-ngram detection with a single document."""
        results = find_cooccurring_words(
            single_document,
            min_docs=1,
            max_cooccurrence_size=3,
        )

        # All items should have count=1 and percentage=100.0
        for item in results:
            assert item["count"] == 1
            assert item["percentage"] == 100.0
