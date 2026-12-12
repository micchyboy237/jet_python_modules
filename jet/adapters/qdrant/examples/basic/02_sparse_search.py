from qdrant_client.models import NamedSparseVector, SparseVector, SparseVectorParams

COLLECTION_NAME_SPARSE = "sparse_search"

# Create Collection with Sparse Support
if not client.collection_exists(COLLECTION_NAME_SPARSE):
    client.create_collection(
        collection_name=COLLECTION_NAME_SPARSE,
        vectors_config={},  # No dense vectors
        sparse_vectors_config={
            "text_sparse": SparseVectorParams(index=SparseVectorParams.IndexType.BM25)
        },
    )

# Indexing (Qdrant can auto-generate sparse vectors from text if using the right client methods)
# Note: In recent versions, you can pass text directly if using the 'models' integration,
# otherwise you must provide indices and values for the sparse vector.
# For manual BM25, you'd typically use a library like rank-bm25 to get weights.

# Searching
results = client.search(
    collection_name=COLLECTION_NAME_SPARSE,
    query_vector=NamedSparseVector(
        name="text_sparse", vector=SparseVector(indices=[...], values=[...])
    ),
    limit=5,
)
