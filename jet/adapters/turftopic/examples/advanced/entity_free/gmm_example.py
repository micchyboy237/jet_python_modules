# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/gmm_example.py
import spacy
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import GMM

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
        if token.pos_ in ["NOUN", "PROPN"]
        and not token.ent_type_
        and not token.is_stop
        and len(token) > 1
    ]


vectorizer = CountVectorizer(tokenizer=noun_only_tokenizer, min_df=2, max_df=0.95)
encoder = LlamaCppEncoder()
pca = PCA(n_components=10, random_state=42)

model = GMM(
    n_components=10,
    encoder=encoder,
    vectorizer=vectorizer,
    dimensionality_reduction=pca,
    weight_prior="dirichlet",
    feature_importance="c-tf-idf",
    random_state=42,
)

print("Fitting GMM (Nouns Only, No Entities)...")
document_topic_matrix = model.fit_transform(CORPUS_LG_ENTS)

print("\nDiscovered Topics:")
model.print_topics(top_k=5)

# Visualize Density
try:
    print("\nGenerating Density Plot...")
    fig = model.plot_density(show_points=True)
    # fig.show()
except Exception as e:
    print(f"Could not plot density: {e}")

# Analyze
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
