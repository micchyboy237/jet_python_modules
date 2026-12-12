from jet.adapters.llama_cpp.rerank_utils import rerank

# Extract texts from Qdrant results
candidate_texts = [hit.payload["text"] for hit in results.points]
query = "giant panda"

# Rerank using your llama.cpp cross-encoder
final_results = rerank(
    query=query,
    documents=candidate_texts,
    top_n=3,
    method="auto",  # Uses model if available, falls back to BM25
)

for r in final_results:
    print(f"Rank {r['rank']}: {r['text']}")
