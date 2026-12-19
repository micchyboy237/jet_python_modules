import itertools
from collections import Counter, defaultdict
from itertools import islice, tee
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple, Union

from jet.logger import logger
from jet.wordnet.pos_tagger_light import POSTagEnum, POSTagger, POSTagType
from jet.wordnet.sentence import split_by_punctuations
from jet.wordnet.similarity import filter_different_texts
from jet.wordnet.stopwords import StopWords
from jet.wordnet.words import count_words, get_words
from jet.wordnet.words._words import split_words
from nltk.tokenize import sent_tokenize
from tqdm import tqdm


def get_ngrams(
    texts: Union[str, List[str]],
    min_words: int = 1,
    min_count: Optional[int] = None,
    max_words: Optional[int] = None,
) -> List[str]:
    ngrams_dict = count_ngrams(
        texts, min_words=min_words, min_count=min_count, max_words=max_words
    )
    return list(ngrams_dict.keys())


def separate_ngram_lines(
    texts: str | list[str], punctuations_split: list[str] = [",", "/", ":"]
) -> list[str]:
    if isinstance(texts, str):
        texts = [texts]
    results: list[str] = []
    for text in texts:
        # Remove empty strings and strip whitespace
        text = text.strip()
        if not text:
            continue
        lines = text.splitlines()
        lines = list(set(lines))  # Remove duplicates
        for line in lines:
            sub_lines = split_by_punctuations(line.strip(), punctuations_split)
            results.extend([s.strip() for s in sub_lines if s.strip()])
    # Sort results to ensure consistent order
    return sorted(results)


def extract_ngrams(
    texts: Union[str, List[str]], min_words: int = 1, max_words: Optional[int] = None
) -> list[str]:
    """Extract n-grams from texts.

    Args:
        texts: Input text(s)
        min_words: Minimum number of words in n-grams
        max_words: Maximum number of words in n-grams. If None, uses min_words.

    Returns:
        List of n-grams
    """
    if isinstance(texts, str):
        texts = [texts]
    lines = separate_ngram_lines(texts)
    ngrams: list[str] = []
    for line in lines:
        n_min = min_words
        # Handle None max_words by using min_words as default
        n_max = max_words if max_words is not None else min_words

        if n_max > n_min:
            for n_val in range(n_min, n_max + 1):
                ngrams.extend(get_words(line, n_val))
        else:
            ngrams.extend(get_words(line, n_min))
    return ngrams


def _extract_unique_ngrams_per_text(
    text: str, min_words: int = 1, max_words: Optional[int] = None
) -> Set[str]:
    """Extract unique n-grams from a single text."""
    if not text.strip():
        return set()

    lines = separate_ngram_lines([text])
    unique_ngrams: Set[str] = set()

    for line in lines:
        n_min = min_words
        n_max = max_words if max_words else count_words(line)

        if n_max > n_min:
            for n_val in range(n_min, n_max + 1):
                line_ngrams = get_words(line, n_val)
                unique_ngrams.update(line_ngrams)
        else:
            line_ngrams = get_words(line, n_min)
            unique_ngrams.update(line_ngrams)

    return unique_ngrams


def count_ngrams(
    texts: Union[str, List[str]],
    min_words: int = 1,
    min_count: Optional[int] = None,
    max_words: Optional[int] = None,
    from_start: bool = False,
    case_sensitive: bool = False,
    include_percentage: bool = False,
):
    """
    Count n-grams by text occurrence (each n-gram counted once per text).

    Args:
        texts: Input text(s)
        min_words: Minimum number of words in n-grams
        min_count: Minimum frequency threshold (number of texts containing the n-gram)
        max_words: Maximum number of words in n-grams. If None, uses min_words.
        from_start: If True, only extract n-grams from the start of each line
        case_sensitive: If False, convert texts to lowercase
        include_percentage: If True, return dict with 'count' and 'percentage' keys

    Returns:
        If include_percentage=False: Dictionary mapping n-grams to their text occurrence count
        If include_percentage=True: Dictionary mapping n-grams to dict with 'count' and 'percentage'
    """
    if isinstance(texts, str):
        texts = [texts]

    # Convert texts to lowercase if case_sensitive is False
    if not case_sensitive:
        texts = [text.lower() for text in texts]

    # Handle empty input
    if not texts or all(not text.strip() for text in texts):
        return {}

    # Filter out empty texts for counting total docs
    valid_texts = [text for text in texts if text.strip()]
    total_docs = len(valid_texts)

    if total_docs == 0:
        return {}

    # Set max_words to min_words if None
    if max_words is None:
        max_words = min_words

    # Count n-grams by text occurrence (unique per text)
    ngram_text_counter: Counter = Counter()

    for text in valid_texts:
        if from_start:
            lines = separate_ngram_lines([text])
            for line in lines:
                # For from_start, we still want unique n-grams per line within this text
                line_ngrams = extract_ngrams(
                    line, min_words=min_words, max_words=max_words
                )
                # Get unique n-grams from this line
                unique_line_ngrams = set(line_ngrams)
                ngram_text_counter.update(unique_line_ngrams)
        else:
            # Get unique n-grams from entire text
            unique_text_ngrams = _extract_unique_ngrams_per_text(
                text, min_words=min_words, max_words=max_words
            )
            ngram_text_counter.update(unique_text_ngrams)

    if include_percentage:
        ngrams_dict = {
            ngram: {"count": count, "percentage": round((count / total_docs) * 100, 2)}
            for ngram, count in ngram_text_counter.items()
            if not min_count or count >= min_count
        }
        return dict(
            sorted(ngrams_dict.items(), key=lambda x: x[1]["count"], reverse=True)
        )
    else:
        ngrams_dict = {
            ngram: count
            for ngram, count in ngram_text_counter.items()
            if not min_count or count >= min_count
        }
        return dict(sorted(ngrams_dict.items(), key=lambda x: x[1], reverse=True))


def get_most_common_ngrams(
    texts: Union[str, List[str]],
    min_words: int = 1,
    min_count: int = 2,
    max_words: Optional[int] = None,
    include_percentage: bool = False,
) -> Union[dict[str, int], dict[str, dict]]:
    """
    Get most common n-grams filtered by stopwords.

    Args:
        texts: Input text(s)
        min_words: Minimum number of words in n-grams
        min_count: Minimum frequency threshold (number of texts containing the n-gram)
        max_words: Maximum number of words in n-grams
        include_percentage: If True, include percentage of document occurrence

    Returns:
        Dictionary of n-grams with counts (and optionally percentages)
    """
    if isinstance(texts, str):
        texts = [texts]
    texts = [text.lower() for text in texts if text.strip()]
    if not texts:
        return {}

    ngrams_result = count_ngrams(
        texts,
        min_words=min_words,
        min_count=min_count,
        max_words=max_words,
        include_percentage=include_percentage,
    )

    if not ngrams_result:
        return {}

    stopwords = StopWords()
    filtered_ngrams = {}

    for ngram, value in ngrams_result.items():
        # Handle both old format (int) and new format (dict)
        if include_percentage:
            count = value["count"]
        else:
            count = value

        ngram_words = get_words(ngram)
        start = ngram_words[0]
        end = ngram_words[-1]
        if start in stopwords.english_stop_words or end in stopwords.english_stop_words:
            continue

        if include_percentage:
            filtered_ngrams[ngram] = value
        else:
            filtered_ngrams[ngram] = count

    return filtered_ngrams


def count_ngrams_with_texts(
    texts: List[str],
    min_words: int = 1,
    min_count: int = 2,
    max_words: Optional[int] = None,
    include_percentage: bool = False,
) -> List[Dict[str, Union[str, int, float, List[int]]]]:
    """
    Count n-grams in texts and track their occurrences with text indices.

    Note: min_count now refers to document occurrence (number of texts containing the n-gram),
    not total occurrence count.

    Args:
        texts: List of input texts to analyze.
        min_words: Minimum number of words in n-grams.
        min_count: Minimum frequency threshold (number of texts containing the n-gram).
        max_words: Maximum number of words in n-grams. If None, uses min_words.
        include_percentage: If True, include percentage of document occurrence.

    Returns:
        List of dictionaries containing n-gram, word count, document count,
        total count, percentage (if requested), and sorted text indices,
        sorted by document count (descending), total count (descending), and n-gram (alphabetically).
    """
    logger.debug(
        f"Processing {len(texts)} texts with min_words={min_words}, min_count={min_count}, max_words={max_words}"
    )

    if not texts or all(not text.strip() for text in texts):
        logger.debug("No valid texts provided")
        return []

    # Filter valid texts
    valid_texts = [(idx, text) for idx, text in enumerate(texts) if text.strip()]
    total_docs = len(valid_texts)

    if total_docs == 0:
        return []

    # Set max_words to min_words if None
    if max_words is None:
        max_words = min_words

    # Track both document occurrence and total count
    ngrams_dict: Dict[str, Dict[str, Union[int, Set[int]]]] = defaultdict(
        lambda: {"doc_count": 0, "total_count": 0, "texts": set()}
    )

    for text_idx, text in tqdm(valid_texts, desc="Processing texts"):
        # Get unique n-grams from this text for document counting
        unique_ngrams = _extract_unique_ngrams_per_text(
            text.lower(), min_words=min_words, max_words=max_words
        )

        # Also get all n-grams (with duplicates) for total count
        all_ngrams = extract_ngrams(
            text.lower(), min_words=min_words, max_words=max_words
        )

        logger.debug(
            f"Text {text_idx}: {len(unique_ngrams)} unique n-grams, {len(all_ngrams)} total n-grams"
        )

        # Update document count (each n-gram counted once per text)
        for ngram in unique_ngrams:
            ngrams_dict[ngram]["doc_count"] += 1
            ngrams_dict[ngram]["texts"].add(text_idx)

        # Update total count (all occurrences)
        for ngram in all_ngrams:
            ngrams_dict[ngram]["total_count"] += 1

    result = []
    for ngram, data in ngrams_dict.items():
        # Filter by document occurrence (not total count)
        if data["doc_count"] < min_count:
            continue

        entry = {
            "ngram": ngram,
            "n": count_words(ngram),
            "doc_count": data["doc_count"],
            "total_count": data["total_count"],
            "texts": sorted(list(data["texts"])),
        }

        if include_percentage:
            entry["percentage"] = round((data["doc_count"] / total_docs) * 100, 2)

        result.append(entry)

    # Sort by document count (descending), total count (descending), and n-gram (alphabetically)
    result = sorted(
        result, key=lambda x: (-x["doc_count"], -x["total_count"], x["ngram"])
    )
    logger.debug(f"Returning {len(result)} n-grams with doc_count >= {min_count}")

    return result


def group_sentences_by_ngram(
    sentences: List[str],
    min_words: int = 2,
    top_n: int = 2,
    is_start_ngrams: bool = True,
    includes_pos: List[POSTagType] = [],
) -> Dict[str, List[str]]:
    sentence_ngrams = defaultdict(list)
    tagger = POSTagger()
    includes_pos_lower = [
        pos.value.lower() if isinstance(pos, POSTagEnum) else pos.lower()
        for pos in includes_pos
    ]
    for sentence in tqdm(sentences, desc="Grouping sentences"):
        ngrams_list = get_words(sentence, min_words)
        if not ngrams_list:
            continue
        valid_ngrams = []
        if includes_pos:
            for ngram in ngrams_list:
                pos_results = tagger.process_and_tag(ngram)
                all_words_valid = all(
                    any(
                        pos.lower() in includes_pos_lower
                        for pos in (
                            pos_result["pos"]
                            if isinstance(pos_result["pos"], list)
                            else [pos_result["pos"]]
                        )
                    )
                    for pos_result in pos_results
                )
                if all_words_valid:
                    valid_ngrams.append(ngram)
        else:
            valid_ngrams = ngrams_list
        if is_start_ngrams and valid_ngrams:
            sentence_ngrams[valid_ngrams[0]].append(sentence)
        elif not is_start_ngrams:
            unique_ngrams = set(valid_ngrams)
            for ngram in unique_ngrams:
                sentence_ngrams[ngram].append(sentence)
    optimized_groups = {}
    for ngram, group_sentences in tqdm(
        sentence_ngrams.items(), desc="Optimizing groups"
    ):
        sorted_group_sentences = sorted(
            group_sentences, key=lambda s: (count_words(s), sentences.index(s))
        )
        optimized_groups[ngram] = sorted_group_sentences[:top_n]
    return optimized_groups


def n_gram_frequency(sentence, n=2):
    """Calculate the frequency of n-grams in a sentence"""
    n_grams = [sentence[i : i + n] for i in range(len(sentence) - n + 1)]
    return Counter(n_grams)


def calculate_n_gram_diversity(freq):
    """Calculate diversity based on the count of unique n-grams"""
    return len(freq)


def get_ngram_weight(all_ngrams, sentence_ngrams, previous_ngrams):
    penalty = sum(ngram in previous_ngrams for ngram in sentence_ngrams)
    return (
        sum(1 / all_ngrams[ngram] for ngram in sentence_ngrams if ngram in all_ngrams)
        + penalty
    )


def sort_sentences(sentences: List[str], n: int) -> List[str]:
    # Count n-grams by document occurrence (unique per sentence)
    all_ngrams_doc_freq: Counter = Counter()
    sentence_ngrams_dict = {}

    for sentence in tqdm(sentences, desc="Precomputing n-grams"):
        # Get unique n-grams from this sentence
        unique_ngrams = set(get_ngrams(sentence, n))
        sentence_ngrams_dict[sentence] = list(unique_ngrams)
        # Count document occurrence (each n-gram once per sentence)
        all_ngrams_doc_freq.update(unique_ngrams)

    sorted_sentences = []
    remaining_sentences = sentences.copy()

    for _ in tqdm(range(len(remaining_sentences)), desc="Sorting sentences"):
        if sorted_sentences:
            previous_ngrams = set(get_ngrams(sorted_sentences[-1], n))
        else:
            previous_ngrams = set()

        remaining_sentences.sort(
            key=lambda sentence: (
                get_ngram_weight(
                    all_ngrams_doc_freq,
                    set(sentence_ngrams_dict[sentence]),
                    previous_ngrams,
                ),
                sentence,
            )
        )
        sorted_sentences.append(remaining_sentences.pop(0))

    return sorted_sentences


def filter_and_sort_sentences_by_ngrams(
    sentences: List[str], n: int = 2, top_n: int = 2, is_start_ngrams: bool = True
) -> List[str]:
    sentence_ngrams = defaultdict(list)
    # Count n-grams by document occurrence
    all_ngrams_doc_freq: Counter = Counter()

    for sentence in tqdm(sentences, desc="Grouping sentences"):
        ngrams_list = get_ngrams(sentence, n)
        unique_ngrams = set(ngrams_list)

        # Count document occurrence (each n-gram once per sentence)
        all_ngrams_doc_freq.update(unique_ngrams)

        if is_start_ngrams and ngrams_list:
            sentence_ngrams[" ".join(ngrams_list[:1])].append(sentence)
        elif not is_start_ngrams:
            for ngram in unique_ngrams:
                sentence_ngrams[ngram].append(sentence)

    optimized_groups = {
        ngram: group_sentences[:top_n]
        for ngram, group_sentences in sentence_ngrams.items()
    }
    flattened_sentences = list(
        set(itertools.chain.from_iterable(optimized_groups.values()))
    )
    # Stable sort with secondary key (lexicographical order)
    sorted_sentences = sort_sentences(flattened_sentences, n)
    final_sorted_sentences = sorted(
        sorted_sentences,
        key=lambda x: (
            get_ngram_weight(all_ngrams_doc_freq, set(get_ngrams(x, n)), set()),
            sorted_sentences.index(x),
            x,
        ),
    )
    return final_sorted_sentences[:top_n]


def filter_and_sort_sentences_by_similarity(
    sentences: List[str], min_words=2, threshold=0.8
) -> List[str]:
    filtered_sentences = filter_different_texts(sentences, threshold)
    sorted_sentences = sort_sentences(filtered_sentences, min_words)
    return sorted_sentences


def recursive_filter(
    texts: List[str], max_n: int, depth: int = 0, max_depth: int = 10
) -> Tuple[List[str], List[str]]:
    if depth > max_depth:
        return texts, []

    # Count n-grams by text occurrence
    ngram_text_counter: Counter = Counter()
    text_ngram_sets = {}

    for text in texts:
        text_ngrams = _extract_unique_ngrams_per_text(
            text, min_words=1, max_words=max_n
        )
        text_ngram_sets[text] = text_ngrams
        ngram_text_counter.update(text_ngrams)

    passed_texts = []
    failed_texts = []

    for text, ngrams in text_ngram_sets.items():
        # Check if all n-grams in this text appear in at most max_n texts
        if all(ngram_text_counter[ngram] <= max_n for ngram in ngrams):
            passed_texts.append(text)
        else:
            failed_texts.append(text)

    if failed_texts:
        additional_passed, _ = recursive_filter(
            failed_texts, max_n, depth + 1, max_depth
        )
        passed_texts.extend(additional_passed)

    return passed_texts, failed_texts


def get_total_unique_ngrams(ngram_counter):
    return len(ngram_counter)


def get_total_counts_of_ngrams(ngram_counter):
    return sum(ngram_counter.values())


def get_specific_ngram_count(ngram_counter, specific_ngram):
    return ngram_counter[specific_ngram]


def get_ngrams_by_range(
    texts: Union[str, List[str]],
    min_words: int,
    count: Optional[Union[int, Tuple[int, int]]] = None,
    max_words: Optional[int] = None,
    show_count: bool = False,
    include_percentage: bool = False,
) -> Union[List[str], List[Dict[str, Union[str, int, float]]]]:
    """
    Get n-grams filtered by their text occurrence count.

    Args:
        texts: Input text(s)
        min_words: Minimum number of words in n-grams
        count: Filter by minimum count or count range (number of texts containing the n-gram)
        max_words: Maximum number of words in n-grams. If None, uses min_words.
        show_count: If True, return dictionaries with count information
        include_percentage: If True and show_count=True, include percentage of document occurrence

    Returns:
        List of n-grams or list of dictionaries with n-gram, count, and optionally percentage
    """
    if isinstance(texts, str):
        texts = [texts]

    # Filter valid texts
    valid_texts = [text for text in texts if text.strip()]
    total_docs = len(valid_texts)

    if total_docs == 0:
        return []

    # Set max_words to min_words if None
    if max_words is None:
        max_words = min_words

    # Count n-grams by text occurrence
    ngram_text_counter: Counter = Counter()

    for text in valid_texts:
        unique_text_ngrams = _extract_unique_ngrams_per_text(
            text, min_words=min_words, max_words=max_words
        )
        ngram_text_counter.update(unique_text_ngrams)

    results = []

    def add_result(ngram, n_count):
        if show_count:
            result_dict = {"ngram": ngram, "n": count_words(ngram), "count": n_count}
            if include_percentage:
                result_dict["percentage"] = round((n_count / total_docs) * 100, 2)
            results.append(result_dict)
        else:
            results.append((ngram, n_count))

    for ngram, n_count in ngram_text_counter.items():
        if isinstance(count, tuple):
            count_min, count_max = (
                (count[0], float("inf")) if len(count) == 1 else count
            )
            if count_min <= n_count <= count_max:
                add_result(ngram, n_count)
        elif isinstance(count, int) and count <= n_count:
            add_result(ngram, n_count)
        elif count is None:
            add_result(ngram, n_count)

    # Sort results by count in descending order
    if show_count:
        results.sort(key=lambda x: x["count"], reverse=True)
        return results
    else:
        results.sort(key=lambda x: x[1], reverse=True)
        return [ngram for ngram, _ in results]


def filter_texts_by_multi_ngram_count(
    texts: List[str],
    min_words: int,
    count: Union[int, Tuple[int, int]],
    max_words: int = 1,
    count_all_ngrams: bool = True,
) -> List[str]:
    ngrams_list = get_ngrams_by_range(
        texts, min_words=min_words, count=count, max_words=max_words, show_count=True
    )
    ngrams_dict = {
        ngram_dict["ngram"]: ngram_dict["count"] for ngram_dict in ngrams_list
    }
    if isinstance(count, tuple):
        count_min, count_max = (count[0], float("inf")) if len(count) == 1 else count
    else:
        count_min = count
        count_max = float("inf")
    filtered_texts = []
    if count_all_ngrams:
        for text in tqdm(texts, desc="Filtering texts"):
            text_words = get_words(text, min_words)
            if all(word in ngrams_dict for word in text_words):
                filtered_texts.append(text)
    else:
        for text in tqdm(texts, desc="Filtering texts"):
            match_ngrams_dict = {
                ngram: ngrams_dict[ngram] for ngram in ngrams_dict if ngram in text
            }
            n_counts = match_ngrams_dict.values()
            has_violating_count = False
            for n_count in n_counts:
                if not count_min <= n_count <= count_max:
                    has_violating_count = True
                    break
            if has_violating_count or not match_ngrams_dict:
                continue
            filtered_texts.append(text)
    return filtered_texts


def nwise(iterable: Iterable[str], n: int = 1) -> Iterator[Tuple[str, ...]]:
    """
    Returns a sliding window (of width n) over data from the iterable, treating
    newlines as separators so words on different lines are not considered adjacent.

    Args:
        iterable: An iterable of strings (e.g., a string split into words or lines,
                  or a list of strings where each string is treated as a line)
        n: Size of the sliding window

    Returns:
        An iterator of tuples, each containing n consecutive items from the same line
    """
    if n < 1:
        return

    # Check if input is a single string or an iterable of strings
    if isinstance(iterable, str):
        lines = iterable.splitlines()
    else:
        # Handle iterable of strings (e.g., list of strings) or other iterables
        lines = list(iterable) if iterable else []

    # Process each line independently
    for line in lines:
        # Ensure line is a string before splitting
        if not isinstance(line, str):
            continue
        words = line.split()
        if len(words) < n:
            continue

        # Apply sliding window to words in current line
        iters = tee(words, n)
        for i, it in enumerate(iters):
            next(islice(it, i, i), None)
        yield from zip(*iters)


def get_common_texts(
    texts,
    min_words: int = 1,
    min_count: int = 2,
    max_words: Optional[int] = None,
    includes_pos=["PROPN", "NOUN", "VERB", "ADJ"],
    include_percentage: bool = False,
):
    """
    Get common texts based on POS-filtered n-grams.

    Args:
        texts: List of input texts
        min_words: Minimum number of words in n-grams
        min_count: Minimum frequency threshold (number of texts containing the n-gram)
        max_words: Maximum number of words in n-grams
        includes_pos: List of POS tags to include
        include_percentage: If True, return dict with percentage info instead of just list

    Returns:
        If include_percentage=False: List of common n-grams
        If include_percentage=True: Dict with n-grams as keys and percentage info as values
    """
    tagger = POSTagger()
    # Update each text using tagger.filter_pos
    filtered_texts = []
    for text in tqdm(texts):
        pos_reults = tagger.filter_pos(text, includes_pos)
        filtered_text = [pos_result["word"] for pos_result in pos_reults]
        filtered_text = " ".join(filtered_text)
        filtered_texts.append(filtered_text)

    most_common_dict = get_most_common_ngrams(
        filtered_texts,
        min_words=min_words,
        min_count=min_count,
        max_words=max_words,
        include_percentage=include_percentage,
    )

    if include_percentage:
        return most_common_dict
    else:
        return list(most_common_dict.keys())


def _get_doc_ngram_set(
    text: str,
    sizes: Iterable[int],
    targets: Optional[Set[str]] = None,
) -> Set[str]:
    """
    Unique n-grams of one document (lowercased).
    Never crosses sentence boundaries.
    If `targets` is given, only n-grams in that set are kept.
    """
    ngrams: Set[str] = set()
    for sentence in sent_tokenize(text.lower()):
        words = split_words(sentence)
        for n in sizes:
            for i in range(len(words) - n + 1):
                gram = " ".join(words[i : i + n])
                if targets is None or gram in targets:
                    ngrams.add(gram)
    return ngrams


def score_documents_by_ngrams(
    texts: List[str],
    min_words: int = 1,
    max_words: int = 3,
    min_doc_count: int = 2,
    normalize: bool = False,
    ngrams: Optional[List[str]] = None,
    min_score: float = 0.0,
    min_shared_ngrams: int = 1,
    include_percentage: bool = False,
) -> List[Dict[str, Union[int, str, float]]]:
    """
    Score each document by how widely its n-grams are shared across documents.

    - Each n-gram counts once per document, even if it appears many times.
    - score = sum of document counts of the document's scored n-grams.
    - Without `ngrams`: all n-grams from min_words to max_words are used, and
      only those found in at least `min_doc_count` documents count.
    - With `ngrams`: only those n-grams are scored (case-insensitive).
      min_words, max_words and min_doc_count are ignored.
    - normalize=True divides the score by the number of n-grams in the pool
      (the document's unique n-grams, or the size of your `ngrams` list),
      so long documents don't win just for being long.
    - min_score: drop documents scoring below this (applied after normalize).
      Default 0.0.
    - min_shared_ngrams: drop documents with fewer shared n-grams than this.
      Default 1 (drops documents that share nothing). Use 0 to keep all.
    - include_percentage: If True, include percentage of documents containing each shared n-gram.

    Document counts are computed over all `texts`, so the thresholds never
    change anyone's score.

    Returns:
        List of {"index", "text", "score", "shared_ngrams"} sorted by score
        (descending). If include_percentage=True, also includes "shared_ngrams_details"
        with n-gram, doc_count, and percentage. Ties keep the original document order.
    """
    total_docs = len(texts)

    # Resolve what to score: user's n-grams or all n-grams in the size range
    targets: Optional[Set[str]] = None
    if ngrams:
        targets = {g for g in (" ".join(split_words(n.lower())) for n in ngrams) if g}
        if not targets:
            logger.warning(
                "`ngrams` had no usable entries; falling back to all n-grams"
            )
            targets = None

    if targets:
        sizes = sorted({len(g.split()) for g in targets})
        min_doc_count = 1  # a listed n-gram found in a single doc still counts
        logger.debug(f"Scoring by {len(targets)} given n-grams, sizes={sizes}")
    else:
        if min_words < 1 or max_words < min_words:
            raise ValueError("Require 1 <= min_words <= max_words")
        sizes = list(range(min_words, max_words + 1))

    logger.debug(
        f"Scoring {len(texts)} docs: sizes={sizes}, min_doc_count={min_doc_count}, "
        f"normalize={normalize}, min_score={min_score}, min_shared_ngrams={min_shared_ngrams}"
    )
    if not texts:
        return []

    # Step 1: unique n-grams per document (tokenized once per doc)
    doc_ngrams = [
        _get_doc_ngram_set(t, sizes, targets) if t.strip() else set()
        for t in tqdm(texts, desc="Extracting n-grams")
    ]

    # Step 2: document frequency (sets => 1 count per doc)
    doc_freq: Counter = Counter()
    for ngrams_set in doc_ngrams:
        doc_freq.update(ngrams_set)
    logger.debug(f"Unique n-grams across docs: {len(doc_freq)}")

    # Step 3: score each document, skipping those below the thresholds
    results = []
    dropped = 0
    for idx, (text, ngrams_set) in enumerate(zip(texts, doc_ngrams)):
        shared = [g for g in ngrams_set if doc_freq[g] >= min_doc_count]
        score = float(sum(doc_freq[g] for g in shared))
        if normalize:
            denom = len(targets) if targets else len(ngrams_set)
            score /= denom or 1

        if score < min_score or len(shared) < min_shared_ngrams:
            dropped += 1
            logger.debug(
                f"Doc {idx} dropped: score={score:.4f} (min {min_score}), "
                f"shared={len(shared)} (min {min_shared_ngrams})"
            )
            continue

        result_entry = {
            "index": idx,
            "text": text,
            "score": score,
            "shared_ngrams": len(shared),
        }

        if include_percentage:
            # Add detailed info about shared n-grams with percentages
            shared_details = [
                {
                    "ngram": g,
                    "doc_count": doc_freq[g],
                    "percentage": round((doc_freq[g] / total_docs) * 100, 2),
                }
                for g in shared
            ]
            result_entry["shared_ngrams_details"] = shared_details

        results.append(result_entry)
        # logger.debug(
        #     f"Doc {idx}: score={score:.4f}, shared={len(shared)}/{len(ngrams_set)}"
        # )
    logger.debug(f"Kept {len(results)} docs, dropped {dropped}")

    # Step 4: highest score first, ties keep original order
    results.sort(key=lambda r: (-r["score"], r["index"]))
    if results:
        logger.debug(
            f"Top doc: index={results[0]['index']}, score={results[0]['score']:.4f}"
        )
    return results
