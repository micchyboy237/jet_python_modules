from jet.adapters.turftopic.vectorizers.entity_free import EntityFreeVectorizer

docs = [
    "Apple released a new laptop in California yesterday.",
    "Engineers at Apple built faster laptops with better battery life.",
    "The team launched a new software update for mobile devices.",
    "Software engineers improved performance across desktop and mobile devices.",
]

vectorizer = EntityFreeVectorizer(
    nlp="en_core_web_sm",
    include_pos={"NOUN", "PROPN", "ADJ", "VERB"},
    min_df=2,
)

# Fit vocabulary and transform documents into a sparse document-term matrix
X = vectorizer.fit_transform(docs)

print("Matrix shape:", X.shape)  # (n_docs, n_features)
print("Vocabulary:", vectorizer.get_feature_names_out())
print("Dense counts:\n", X.toarray())

# Generate tokens per doc
processed_docs = [vectorizer.flexible_tokenize(doc) for doc in docs]

for i, tokens in enumerate(processed_docs):
    print(f"Doc {i}:", tokens)
