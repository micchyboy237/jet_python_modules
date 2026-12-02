# jet_python_modules/jet/adapters/turftopic/examples/advanced/entity_free/clustering_recluster_example.py
import spacy
from hdbscan import HDBSCAN
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.mock import CORPUS_LG_ENTS
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import ClusteringTopicModel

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

model = ClusteringTopicModel(
    feature_importance="c-tf-idf",
    vectorizer=vectorizer,
    encoder=encoder,
    clustering=HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom"
    ),
    random_state=42,
)

print("--- Step 1: Initial Clustering (Nouns Only) ---")
labels = model.fit_predict(CORPUS_LG_ENTS)
initial_count = len(model.classes_)
print(f"Initial raw topics found: {initial_count}")
model.print_topics(top_k=5)

print("\n--- Step 2: Reclustering (Merging to 5 topics) ---")
model.reduce_topics(n_reduce_to=5, reduction_method="average", metric="cosine")

final_count = len(model.classes_)
print(f"Final topics after merging: {final_count}")
model.print_topics(top_k=5)

print("\nHierarchy after merging:")
print(model.hierarchy)

# Analyze
print("\nAnalyzing topics with local LLM...")
analyzer = LlamaCppAnalyzer(use_summaries=False)
analysis = model.analyze_topics(analyzer, use_documents=True)
print(analysis.to_df())
