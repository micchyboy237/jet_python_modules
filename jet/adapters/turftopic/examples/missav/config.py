import spacy
from jet.adapters.turftopic.missav import get_missav_videos_by_code
from sklearn.feature_extraction.text import CountVectorizer

print("--- Step 0: Prepare Corpus ---")
code = "juc"
records = get_missav_videos_by_code(code=[code])
corpus = records
print(f"Corpus count: {len(corpus)}")


try:
    nlp_pos_filter = spacy.load("en_core_web_sm")
except OSError:
    raise OSError(
        "Please install en_core_web_sm: python -m spacy download en_core_web_sm"
    )


def noun_only_tokenizer(text):
    """Tokenizes text keeping only Nouns (and proper nouns if not entities)."""
    doc = nlp_pos_filter(text)
    return [
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ["NOUN", "PROPN"]  # Keep only Nouns
        and not token.ent_type_  # Exclude Named Entities (ORG, PERSON, etc.)
        and not token.is_stop  # Exclude stop words
        and len(token) > 1  # Exclude single characters
    ]


entity_free_vectorizer = CountVectorizer(
    tokenizer=noun_only_tokenizer, min_df=2, max_df=0.95
)
