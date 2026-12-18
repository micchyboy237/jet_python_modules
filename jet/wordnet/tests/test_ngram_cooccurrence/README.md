# Word Co-occurrence Tests

This directory contains comprehensive pytest unit tests for the word co-occurrence module.

## Test Structure

- `conftest.py` - Shared fixtures and test data
- `test_generate_ngrams.py` - Tests for n-gram generation
- `test_tokenize_document.py` - Tests for document tokenization
- `test_is_valid_token.py` - Tests for token validation
- `test_is_subspan.py` - Tests for subspan detection
- `test_has_any_subspan.py` - Tests for multi-ngram subspan checking
- `test_find_cooccurring_words.py` - Tests for legacy pair-wise co-occurrence
- `test_find_cooccurring_ngrams.py` - Tests for enhanced multi-ngram co-occurrence

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_generate_ngrams.py

# Run with coverage
pytest tests/ --cov=jet.wordnet.ngram_cooccurrence

# Run specific test class
pytest tests/test_generate_ngrams.py::TestGenerateNgrams

# Run specific test method
pytest tests/test_generate_ngrams.py::TestGenerateNgrams::test_unigrams
```

## Test Coverage

The tests cover:

- ✅ Normal operation scenarios
- ✅ Edge cases (empty inputs, single items, etc.)
- ✅ Error handling and validation
- ✅ Parameter combinations
- ✅ Return type verification
- ✅ Sorting and ordering
- ✅ Backward compatibility

## Fixtures

Common fixtures defined in `conftest.py`:

- `sample_documents` - General purpose sample documents
- `empty_documents` - Empty document list
- `single_document` - Single document list
- `documents_with_special_chars` - Documents with special characters
- `documents_for_cooccurrence` - Documents optimized for co-occurrence testing
- `ngram_range_unigrams` - Unigram range (1, 1)
- `ngram_range_bigrams` - Bigram range (2, 2)
- `ngram_range_mixed` - Mixed range (1, 2)
