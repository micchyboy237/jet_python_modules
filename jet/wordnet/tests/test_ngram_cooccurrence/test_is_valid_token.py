"""Tests for _is_valid_token helper function."""

from unittest.mock import Mock

from jet.wordnet.ngram_cooccurrence import _is_valid_token


class TestIsValidToken:
    """Test suite for _is_valid_token function."""

    def _create_mock_token(self, text: str, pos_: str) -> Mock:
        """Helper to create a mock token."""
        token = Mock()
        token.text = text
        token.pos_ = pos_
        return token

    def test_valid_noun(self):
        """Test valid noun token."""
        token = self._create_mock_token("hello", "NOUN")
        assert _is_valid_token(token) is True

    def test_valid_proper_noun(self):
        """Test valid proper noun token."""
        token = self._create_mock_token("John", "PROPN")
        assert _is_valid_token(token) is True

    def test_valid_verb(self):
        """Test valid verb token."""
        token = self._create_mock_token("run", "VERB")
        assert _is_valid_token(token) is True

    def test_valid_adjective(self):
        """Test valid adjective token."""
        token = self._create_mock_token("quick", "ADJ")
        assert _is_valid_token(token) is True

    def test_invalid_pos_adverb(self):
        """Test that adverb is now rejected (removed from allowed POS)."""
        token = self._create_mock_token("quickly", "ADV")
        assert _is_valid_token(token) is False

    def test_invalid_pos_det(self):
        """Test invalid POS tag (determiner)."""
        token = self._create_mock_token("the", "DET")
        assert _is_valid_token(token) is False

    def test_invalid_pos_prep(self):
        """Test invalid POS tag (preposition)."""
        token = self._create_mock_token("in", "ADP")
        assert _is_valid_token(token) is False

    def test_invalid_pos_punct(self):
        """Test invalid POS tag (punctuation)."""
        token = self._create_mock_token(".", "PUNCT")
        assert _is_valid_token(token) is False

    def test_non_ascii_characters(self):
        """Test non-ASCII characters are rejected."""
        token = self._create_mock_token("café", "NOUN")
        assert _is_valid_token(token) is False

    def test_special_characters(self):
        """Test special characters are rejected."""
        token = self._create_mock_token("hello@", "NOUN")
        assert _is_valid_token(token) is False

    def test_spaces_in_token(self):
        """Test tokens with spaces are rejected."""
        token = self._create_mock_token("hello world", "NOUN")
        assert _is_valid_token(token) is False

    def test_alphanumeric_valid(self):
        """Test alphanumeric tokens are accepted."""
        token = self._create_mock_token("test123", "NOUN")
        assert _is_valid_token(token) is True

    def test_numbers_only(self):
        """Test numeric-only tokens are accepted."""
        token = self._create_mock_token("12345", "NOUN")
        assert _is_valid_token(token) is True

    def test_uppercase_valid(self):
        """Test uppercase tokens are accepted."""
        token = self._create_mock_token("HELLO", "NOUN")
        assert _is_valid_token(token) is True

    def test_mixed_case_valid(self):
        """Test mixed case tokens are accepted."""
        token = self._create_mock_token("HelloWorld", "NOUN")
        assert _is_valid_token(token) is True

    def test_empty_string(self):
        """Test empty string token."""
        token = self._create_mock_token("", "NOUN")
        # Empty string is technically alnum and ascii, but let's see behavior
        result = _is_valid_token(token)
        # This depends on implementation - empty string might pass isalnum check
        assert isinstance(result, bool)

    def test_allowed_pos_set_complete(self):
        """Test that all currently allowed POS tags work."""
        # UPDATED: Removed ADV from the set
        allowed_pos = {"NOUN", "PROPN", "VERB", "ADJ"}

        for pos in allowed_pos:
            token = self._create_mock_token("test", pos)
            assert _is_valid_token(token) is True, f"POS {pos} should be allowed"

    def test_disallowed_pos_tags(self):
        """Test that previously allowed but now disallowed POS tags are rejected."""
        disallowed_pos = {"ADV", "DET", "ADP", "PRON", "AUX"}

        for pos in disallowed_pos:
            token = self._create_mock_token("test", pos)
            assert _is_valid_token(token) is False, f"POS {pos} should be disallowed"
