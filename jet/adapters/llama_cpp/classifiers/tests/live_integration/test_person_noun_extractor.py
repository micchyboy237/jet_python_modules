"""
Live Integration Tests for Person Noun Extractor

These tests make actual calls to the LLM service to verify:
1. Correct filtering of person-related vs non-person items
2. Accurate categorization into semantic categories
3. Proper handling of n-grams and edge cases
4. Error handling and edge cases

Requirements:
- LLM service must be running at http://localhost:9080/v1 (or configured endpoint)
- pytest installed
"""

import pytest
from jet.adapters.llama_cpp.classifiers.person_noun_extractor import (
    NounExtractionResult,
    extract_person_relevant_nouns,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_mixed_items() -> list[str]:
    """Sample list with mix of person and non-person items."""
    return [
        "mother",
        "car",
        "doctor",
        "Paris",
        "teacher",
        "laptop",
        "son",
        "happiness",
        "colleague",
    ]


@pytest.fixture
def sample_ngram_items() -> list[str]:
    """Sample list with n-grams and phrases."""
    return [
        "married woman",
        "best friend",
        "office",
        "young boy",
        "tree",
        "tall man",
        "beautiful",
    ]


@pytest.fixture
def sample_empty_items() -> list[str]:
    """Empty list."""
    return []


@pytest.fixture
def sample_whitespace_items() -> list[str]:
    """List with only whitespace items."""
    return ["", "   ", "\t", "\n"]


@pytest.fixture
def sample_proper_nouns_items() -> list[str]:
    """List with proper nouns that should be excluded."""
    return [
        "John",
        "Mary",
        "London",
        "Google",
        "Microsoft",
        "Eiffel Tower",
        "man",
        "woman",
    ]


# ============================================================================
# Basic Extraction Tests
# ============================================================================


class TestBasicExtraction:
    """Test basic extraction functionality."""

    def test_extract_from_mixed_items(self, sample_mixed_items):
        """Test extraction from mixed person/non-person items."""
        result = extract_person_relevant_nouns(sample_mixed_items)

        assert isinstance(result, NounExtractionResult)
        assert len(result.relevant_nouns) > 0

        # Should include person items
        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns
        assert "teacher" in extracted_nouns
        assert "son" in extracted_nouns
        assert "colleague" in extracted_nouns

        # Should exclude non-person items
        assert "car" not in extracted_nouns
        assert "Paris" not in extracted_nouns
        assert "laptop" not in extracted_nouns
        assert "happiness" not in extracted_nouns

    def test_correct_categorization_family_member(self, sample_mixed_items):
        """Test family member categorization."""
        result = extract_person_relevant_nouns(sample_mixed_items)

        mother_noun = next(
            (n for n in result.relevant_nouns if n.noun == "mother"), None
        )
        assert mother_noun is not None
        assert mother_noun.category == "family_member"

        son_noun = next((n for n in result.relevant_nouns if n.noun == "son"), None)
        assert son_noun is not None
        assert son_noun.category == "family_member"

    def test_correct_categorization_role(self, sample_mixed_items):
        """Test role categorization."""
        result = extract_person_relevant_nouns(sample_mixed_items)

        doctor_noun = next(
            (n for n in result.relevant_nouns if n.noun == "doctor"), None
        )
        assert doctor_noun is not None
        assert doctor_noun.category == "role"

        teacher_noun = next(
            (n for n in result.relevant_nouns if n.noun == "teacher"), None
        )
        assert teacher_noun is not None
        assert teacher_noun.category == "role"

    def test_correct_categorization_relationship(self, sample_mixed_items):
        """Test relationship categorization."""
        result = extract_person_relevant_nouns(sample_mixed_items)

        colleague_noun = next(
            (n for n in result.relevant_nouns if n.noun == "colleague"), None
        )
        assert colleague_noun is not None
        assert colleague_noun.category == "relationship"

    def test_preserves_original_item_text(self):
        """Test that original item text is preserved in output."""
        items = ["married woman", "best friend"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "married woman" in extracted_nouns
        assert "best friend" in extracted_nouns


# ============================================================================
# N-gram Tests
# ============================================================================


class TestNgramHandling:
    """Test n-gram and multi-word phrase handling."""

    def test_extract_ngrams(self, sample_ngram_items):
        """Test extraction of n-grams as single units."""
        result = extract_person_relevant_nouns(sample_ngram_items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        # Should include n-grams
        assert "married woman" in extracted_nouns
        assert "best friend" in extracted_nouns
        assert "young boy" in extracted_nouns
        assert "tall man" in extracted_nouns

        # Should exclude non-person items
        assert "office" not in extracted_nouns
        assert "tree" not in extracted_nouns
        assert "beautiful" not in extracted_nouns

    def test_ngram_categorization_other(self, sample_ngram_items):
        """Test that descriptive person phrases are categorized as 'other'."""
        result = extract_person_relevant_nouns(sample_ngram_items)

        married_woman = next(
            (n for n in result.relevant_nouns if n.noun == "married woman"), None
        )
        assert married_woman is not None
        assert married_woman.category == "other"

        young_boy = next(
            (n for n in result.relevant_nouns if n.noun == "young boy"), None
        )
        assert young_boy is not None
        assert young_boy.category == "other"

        tall_man = next(
            (n for n in result.relevant_nouns if n.noun == "tall man"), None
        )
        assert tall_man is not None
        assert tall_man.category == "other"

    def test_ngram_categorization_relationship(self, sample_ngram_items):
        """Test that relationship n-grams are correctly categorized."""
        result = extract_person_relevant_nouns(sample_ngram_items)

        best_friend = next(
            (n for n in result.relevant_nouns if n.noun == "best friend"), None
        )
        assert best_friend is not None
        assert best_friend.category == "relationship"

    def test_complex_ngrams(self):
        """Test complex multi-word phrases."""
        items = [
            "step mother",
            "high school student",
            "close friend",
            "elderly person",
        ]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        # All should be included as they refer to persons
        assert "step mother" in extracted_nouns
        assert "high school student" in extracted_nouns
        assert "close friend" in extracted_nouns
        assert "elderly person" in extracted_nouns


# ============================================================================
# Exclusion Tests
# ============================================================================


class TestExclusionRules:
    """Test that non-person items are properly excluded."""

    def test_exclude_proper_nouns(self, sample_proper_nouns_items):
        """Test that proper nouns are excluded."""
        result = extract_person_relevant_nouns(sample_proper_nouns_items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        # Should exclude proper nouns
        assert "John" not in extracted_nouns
        assert "Mary" not in extracted_nouns
        assert "London" not in extracted_nouns
        assert "Google" not in extracted_nouns
        assert "Microsoft" not in extracted_nouns
        assert "Eiffel Tower" not in extracted_nouns

        # Should include common person nouns
        assert "man" in extracted_nouns
        assert "woman" in extracted_nouns

    def test_exclude_locations(self):
        """Test that locations are excluded."""
        items = ["office", "park", "city", "kitchen", "hospital", "school", "doctor"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        assert "office" not in extracted_nouns
        assert "park" not in extracted_nouns
        assert "city" not in extracted_nouns
        assert "kitchen" not in extracted_nouns
        assert "hospital" not in extracted_nouns
        assert "school" not in extracted_nouns
        assert "doctor" in extracted_nouns

    def test_exclude_objects(self):
        """Test that objects/possessions are excluded."""
        items = ["car", "house", "phone", "laptop", "wallet", "keys", "tree", "teacher"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        assert "car" not in extracted_nouns
        assert "house" not in extracted_nouns
        assert "phone" not in extracted_nouns
        assert "laptop" not in extracted_nouns
        assert "wallet" not in extracted_nouns
        assert "keys" not in extracted_nouns
        assert "tree" not in extracted_nouns
        assert "teacher" in extracted_nouns

    def test_exclude_abstract_concepts(self):
        """Test that abstract concepts are excluded."""
        items = [
            "happiness",
            "time",
            "speed",
            "love",
            "freedom",
            "justice",
            "beauty",
            "child",
        ]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        assert "happiness" not in extracted_nouns
        assert "time" not in extracted_nouns
        assert "speed" not in extracted_nouns
        assert "love" not in extracted_nouns
        assert "freedom" not in extracted_nouns
        assert "justice" not in extracted_nouns
        assert "beauty" not in extracted_nouns
        assert "child" in extracted_nouns

    def test_exclude_adjectives_alone(self):
        """Test that standalone adjectives are excluded."""
        items = ["beautiful", "tall", "smart", "happy", "person"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        assert "beautiful" not in extracted_nouns
        assert "tall" not in extracted_nouns
        assert "smart" not in extracted_nouns
        assert "happy" not in extracted_nouns
        assert "person" in extracted_nouns

    def test_exclude_numbers_and_generic_nouns(self):
        """Test that numbers and generic non-person nouns are excluded."""
        items = [
            "one",
            "two",
            "hundred",
            "day",
            "night",
            "year",
            "life",
            "body",
            "law",
            "weather",
            "woman",
        ]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        assert "one" not in extracted_nouns
        assert "two" not in extracted_nouns
        assert "hundred" not in extracted_nouns
        assert "day" not in extracted_nouns
        assert "night" not in extracted_nouns
        assert "year" not in extracted_nouns
        assert "life" not in extracted_nouns
        assert "body" not in extracted_nouns
        assert "law" not in extracted_nouns
        assert "weather" not in extracted_nouns
        assert "woman" in extracted_nouns

    def test_exclude_verbs_and_adverbs(self):
        """Test that verbs and adverbs are excluded."""
        items = ["run", "quickly", "however", "therefore", "jump", "slowly", "mother"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        assert "run" not in extracted_nouns
        assert "quickly" not in extracted_nouns
        assert "however" not in extracted_nouns
        assert "therefore" not in extracted_nouns
        assert "jump" not in extracted_nouns
        assert "slowly" not in extracted_nouns
        assert "mother" in extracted_nouns


# ============================================================================
# Category Coverage Tests
# ============================================================================


class TestCategoryCoverage:
    """Test all four categories are properly assigned."""

    def test_family_member_category(self):
        """Test various family member terms."""
        items = [
            "mother",
            "father",
            "son",
            "daughter",
            "sibling",
            "cousin",
            "aunt",
            "uncle",
            "grandmother",
            "grandfather",
        ]
        result = extract_person_relevant_nouns(items)

        for noun_info in result.relevant_nouns:
            assert noun_info.category == "family_member", (
                f"{noun_info.noun} should be family_member"
            )

        expected_count = 10
        assert len(result.relevant_nouns) == expected_count

    def test_relationship_category(self):
        """Test various relationship terms."""
        items = [
            "friend",
            "enemy",
            "colleague",
            "boss",
            "neighbor",
            "partner",
            "spouse",
            "husband",
            "wife",
        ]
        result = extract_person_relevant_nouns(items)

        for noun_info in result.relevant_nouns:
            assert noun_info.category == "relationship", (
                f"{noun_info.noun} should be relationship"
            )

        assert len(result.relevant_nouns) == 9

    def test_role_category(self):
        """Test various role terms."""
        items = [
            "doctor",
            "teacher",
            "manager",
            "student",
            "engineer",
            "artist",
            "leader",
            "nurse",
            "lawyer",
        ]
        result = extract_person_relevant_nouns(items)

        for noun_info in result.relevant_nouns:
            assert noun_info.category == "role", f"{noun_info.noun} should be role"

        assert len(result.relevant_nouns) == 9

    def test_other_category(self):
        """Test generic person terms categorized as 'other'."""
        items = [
            "man",
            "woman",
            "person",
            "individual",
            "adult",
            "child",
            "baby",
            "teenager",
            "human",
            "citizen",
        ]
        result = extract_person_relevant_nouns(items)

        for noun_info in result.relevant_nouns:
            assert noun_info.category == "other", f"{noun_info.noun} should be other"

        assert len(result.relevant_nouns) == 10

    def test_mixed_categories(self):
        """Test items from all categories together."""
        items = [
            "mother",  # family_member
            "friend",  # relationship
            "doctor",  # role
            "man",  # other
        ]
        result = extract_person_relevant_nouns(items)

        categories_found = {n.category for n in result.relevant_nouns}

        assert "family_member" in categories_found
        assert "relationship" in categories_found
        assert "role" in categories_found
        assert "other" in categories_found

        assert len(result.relevant_nouns) == 4


# ============================================================================
# Edge Cases and Error Handling
# ============================================================================


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_list_raises_error(self, sample_empty_items):
        """Test that empty list raises ValueError."""
        with pytest.raises(ValueError, match="Input list cannot be empty"):
            extract_person_relevant_nouns(sample_empty_items)

    def test_whitespace_only_items_raises_error(self, sample_whitespace_items):
        """Test that list with only whitespace items raises ValueError."""
        with pytest.raises(ValueError, match="Input list cannot be empty"):
            extract_person_relevant_nouns(sample_whitespace_items)

    def test_single_item_input(self):
        """Test extraction with a single item."""
        items = ["doctor"]
        result = extract_person_relevant_nouns(items)

        assert len(result.relevant_nouns) == 1
        assert result.relevant_nouns[0].noun == "doctor"
        assert result.relevant_nouns[0].category == "role"

    def test_all_non_person_items(self):
        """Test input with only non-person items returns empty list."""
        items = ["car", "tree", "happiness", "London", "laptop"]
        result = extract_person_relevant_nouns(items)

        assert len(result.relevant_nouns) == 0

    def test_all_person_items(self):
        """Test input with only person items."""
        items = ["mother", "doctor", "friend", "man"]
        result = extract_person_relevant_nouns(items)

        assert len(result.relevant_nouns) == 4

        categories = {n.category for n in result.relevant_nouns}
        assert "family_member" in categories
        assert "role" in categories
        assert "relationship" in categories
        assert "other" in categories

    def test_result_structure(self):
        """Test that result has correct structure."""
        items = ["mother", "doctor"]
        result = extract_person_relevant_nouns(items)

        assert hasattr(result, "relevant_nouns")
        assert isinstance(result.relevant_nouns, list)

        for noun_info in result.relevant_nouns:
            assert hasattr(noun_info, "noun")
            assert hasattr(noun_info, "category")
            assert isinstance(noun_info.noun, str)
            assert noun_info.category in [
                "family_member",
                "relationship",
                "role",
                "other",
            ]

    def test_temperature_parameter(self):
        """Test that temperature parameter affects behavior (lower = more deterministic)."""
        items = ["mother", "doctor", "friend"]

        # Run twice with low temperature for consistency
        result1 = extract_person_relevant_nouns(items, temperature=0.1)
        result2 = extract_person_relevant_nouns(items, temperature=0.1)

        # Results should be identical with low temperature
        assert len(result1.relevant_nouns) == len(result2.relevant_nouns)

        nouns1 = sorted([n.noun for n in result1.relevant_nouns])
        nouns2 = sorted([n.noun for n in result2.relevant_nouns])
        assert nouns1 == nouns2

    def test_items_with_extra_whitespace(self):
        """Test that items with extra whitespace are handled correctly."""
        items = ["  mother  ", " doctor ", "  car  "]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        # Should preserve original text but LLM should still classify correctly
        assert "mother" in extracted_nouns or "  mother  " in extracted_nouns
        assert "doctor" in extracted_nouns or " doctor " in extracted_nouns
        assert "car" not in extracted_nouns

    def test_duplicate_items(self):
        """Test handling of duplicate items."""
        items = ["mother", "mother", "doctor"]
        result = extract_person_relevant_nouns(items)

        # Both duplicates might be included or deduplicated by LLM
        # Just verify the items are recognized
        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns


# ============================================================================
# Comprehensive Integration Tests
# ============================================================================


class TestComprehensiveScenarios:
    """Test comprehensive real-world scenarios."""

    def test_example_from_docstring_1(self):
        """Test Example 1 from docstring."""
        items = ["mother", "John", "car", "doctor", "Paris"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns
        assert len(result.relevant_nouns) == 2

    def test_example_from_docstring_2(self):
        """Test Example 2 from docstring."""
        items = ["married woman", "office", "best friend", "laptop"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "married woman" in extracted_nouns
        assert "best friend" in extracted_nouns
        assert len(result.relevant_nouns) == 2

    def test_example_from_docstring_3(self):
        """Test Example 3 from docstring."""
        items = ["teacher", "happiness", "son", "tree", "colleague", "London"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "teacher" in extracted_nouns
        assert "son" in extracted_nouns
        assert "colleague" in extracted_nouns
        assert len(result.relevant_nouns) == 3

    def test_main_example_scenario(self):
        """Test the example from __main__ block."""
        items = [
            "husband",
            "one",
            "day",
            "woman",
            "one day",
            "married",
            "wife",
            "body",
            "beautiful",
            "time",
            "however",
            "mother",
            "man",
            "house",
            "life",
            "son",
            "married woman",
            "law",
            "best friend",
            "young boy",
            "teacher",
            "happiness",
            "colleague",
            "London",
            "doctor",
        ]

        result = extract_person_relevant_nouns(items)

        # Should find person-related items
        assert len(result.relevant_nouns) > 0

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        # Verify key items are included
        assert "husband" in extracted_nouns
        assert "woman" in extracted_nouns
        assert "wife" in extracted_nouns
        assert "mother" in extracted_nouns
        assert "man" in extracted_nouns
        assert "son" in extracted_nouns
        assert "married woman" in extracted_nouns
        assert "best friend" in extracted_nouns
        assert "young boy" in extracted_nouns
        assert "teacher" in extracted_nouns
        assert "colleague" in extracted_nouns
        assert "doctor" in extracted_nouns

        # Verify non-person items are excluded
        assert "one" not in extracted_nouns
        assert "day" not in extracted_nouns
        assert "one day" not in extracted_nouns
        assert "married" not in extracted_nouns  # adjective alone
        assert "body" not in extracted_nouns
        assert "beautiful" not in extracted_nouns
        assert "time" not in extracted_nouns
        assert "however" not in extracted_nouns
        assert "house" not in extracted_nouns
        assert "life" not in extracted_nouns
        assert "law" not in extracted_nouns
        assert "happiness" not in extracted_nouns
        assert "London" not in extracted_nouns

    def test_category_breakdown_accuracy(self):
        """Test that category breakdown is accurate."""
        items = [
            "mother",
            "father",
            "friend",
            "colleague",
            "doctor",
            "teacher",
            "man",
            "woman",
        ]

        result = extract_person_relevant_nouns(items)

        # Count categories
        categories = {}
        for noun_info in result.relevant_nouns:
            categories[noun_info.category] = categories.get(noun_info.category, 0) + 1

        # Verify we have all expected categories
        assert "family_member" in categories
        assert "relationship" in categories
        assert "role" in categories
        assert "other" in categories

        # Verify counts (approximately)
        assert categories["family_member"] >= 2  # mother, father
        assert categories["relationship"] >= 2  # friend, colleague
        assert categories["role"] >= 2  # doctor, teacher
        assert categories["other"] >= 2  # man, woman

    def test_large_batch_processing(self):
        """Test processing a larger batch of items."""
        items = [
            # Family members (6 items)
            "mother",
            "father",
            "son",
            "daughter",
            "brother",
            "sister",
            # Relationships (5 items)
            "friend",
            "colleague",
            "boss",
            "neighbor",
            "partner",
            # Roles (5 items)
            "doctor",
            "teacher",
            "engineer",
            "nurse",
            "lawyer",
            # Other (5 items)
            "man",
            "woman",
            "person",
            "child",
            "adult",
            # Non-person (6 items - should be excluded)
            "car",
            "house",
            "tree",
            "happiness",
            "London",
            "computer",
        ]

        result = extract_person_relevant_nouns(items)

        # Should have exactly 21 person-related items (6+5+5+5)
        assert len(result.relevant_nouns) == 21

        extracted_nouns = [n.noun for n in result.relevant_nouns]

        # Verify all person items are included
        person_items = items[:21]  # First 21 items are person-related
        for item in person_items:
            assert item in extracted_nouns, f"{item} should be included"

        # Verify non-person items are excluded
        non_person_items = items[21:]  # Last 6 items are non-person
        for item in non_person_items:
            assert item not in extracted_nouns, f"{item} should be excluded"


# ============================================================================
# Performance and Consistency Tests
# ============================================================================


class TestConsistency:
    """Test consistency across multiple runs."""

    def test_consistent_results_same_input(self):
        """Test that same input produces consistent results."""
        items = ["mother", "doctor", "friend", "man"]

        results = []
        for _ in range(3):
            result = extract_person_relevant_nouns(items, temperature=0.1)
            results.append(result)

        # All results should have same number of items
        counts = [len(r.relevant_nouns) for r in results]
        assert all(c == counts[0] for c in counts), f"Inconsistent counts: {counts}"

        # All results should have same nouns
        noun_sets = [sorted([n.noun for n in r.relevant_nouns]) for r in results]
        assert all(ns == noun_sets[0] for ns in noun_sets), (
            f"Inconsistent nouns: {noun_sets}"
        )

    def test_consistent_categorization(self):
        """Test that categorization is consistent across runs."""
        items = ["mother", "doctor", "friend", "man"]

        results = []
        for _ in range(3):
            result = extract_person_relevant_nouns(items, temperature=0.1)
            results.append(result)

        # Check that categories are consistent
        for i in range(len(results) - 1):
            current_nouns = {n.noun: n.category for n in results[i].relevant_nouns}
            next_nouns = {n.noun: n.category for n in results[i + 1].relevant_nouns}

            assert current_nouns == next_nouns, (
                f"Inconsistent categorization between run {i} and {i + 1}"
            )


# ============================================================================
# Real-World Usage Pattern Tests
# ============================================================================


class TestRealWorldPatterns:
    """Test patterns that mimic real-world usage."""

    def test_from_csv_column_simulation(self):
        """Simulate extracting from a CSV column."""
        # Simulating: pd.DataFrame({"words": ["mother", "car", "doctor"]})["words"].tolist()
        items = ["mother", "car", "doctor", "laptop", "teacher"]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns
        assert "teacher" in extracted_nouns
        assert len(result.relevant_nouns) == 3

    def test_from_split_text(self):
        """Simulate splitting text into items."""
        text = "mother,car,doctor,laptop,teacher"
        items = [item.strip() for item in text.split(",")]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns
        assert "teacher" in extracted_nouns

    def test_from_database_query_simulation(self):
        """Simulate extracting from database query results."""

        # Simulating: [row.word for row in query_results]
        class MockRow:
            def __init__(self, word):
                self.word = word

        query_results = [
            MockRow("mother"),
            MockRow("car"),
            MockRow("doctor"),
            MockRow("Paris"),
        ]
        items = [row.word for row in query_results]
        result = extract_person_relevant_nouns(items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns
        assert "car" not in extracted_nouns
        assert "Paris" not in extracted_nouns

    def test_filtering_then_classification_pipeline(self):
        """Test a pipeline where items are pre-filtered before classification."""
        # Simulate some preprocessing
        raw_items = ["MOTHER", "Car", "DOCTOR", "  laptop  ", "Teacher"]

        # Pre-process: normalize case and strip whitespace
        processed_items = [item.strip().lower() for item in raw_items if item.strip()]

        result = extract_person_relevant_nouns(processed_items)

        extracted_nouns = [n.noun for n in result.relevant_nouns]
        assert "mother" in extracted_nouns
        assert "doctor" in extracted_nouns
        assert "teacher" in extracted_nouns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
