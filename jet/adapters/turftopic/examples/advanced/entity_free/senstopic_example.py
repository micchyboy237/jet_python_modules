# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/senstopic_example.py
import spacy
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import SensTopic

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


vectorizer = CountVectorizer(tokenizer=noun_only_tokenizer, min_df=2, max_df=0.95)

encoder = LlamaCppEncoder()

model = SensTopic(
    n_components="auto",
    encoder=encoder,
    vectorizer=vectorizer,
    sparsity=1.0,
    random_state=42,
)

print("Fitting SensTopic (Nouns Only, No Entities)...")
document_topic_matrix = model.fit_transform(CORPUS_LG_ENTS)

print(f"\nAutomatically discovered {len(model.components_)} topics.")
print("\nDiscovered Topics:")
model.print_topics(top_k=5)

try:
    print("\nGenerating Topic Decay Plot...")
    model.plot_topic_decay()
except Exception as e:
    print(f"Could not plot decay: {e}")

print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
