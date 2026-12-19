"""
Demo 05: Embeddings & Custom Search Tool
Shows how to integrate a local embedding server (e.g., llama.cpp embeddings endpoint)
into an agent tool.
"""

import asyncio

from agents import Agent, Runner, function_tool, set_tracing_disabled
from jet.adapters.llama_cpp.config import (
    EMBED_BASE_URL,
    EMBED_MODEL,
    LLM_BASE_URL,
    LLM_MODEL_LG,
)
from jet.adapters.llama_cpp.factory import (
    get_async_embedding_client,
    get_async_llm_client,
)

# 1. Setup Clients
llm_client = get_async_llm_client(LLM_BASE_URL)
embed_client = get_async_embedding_client(EMBED_BASE_URL)

set_tracing_disabled(True)

# 2. Mock Vector Database (In-memory for demo)
# In production, use Chroma, FAISS, or Qdrant
KNOWLEDGE_BASE = [
    {"text": "OpenAI Agents SDK is free and open-source.", "id": 1},
    {"text": "Llama.cpp allows running LLMs locally on consumer hardware.", "id": 2},
    {"text": "Python 3.10+ is required for the Agents SDK.", "id": 3},
]


async def get_embedding(text: str):
    """Get embedding from local server."""
    response = await embed_client.embeddings.create(
        model=EMBED_MODEL,  # Replace with your embedding model name
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(vec1, vec2):
    """Simple cosine similarity calculation."""
    import math

    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot_product / (norm1 * norm2)


# 3. Define Search Tool
@function_tool
def search_knowledge_base(query: str) -> str:
    """Search the local knowledge base for relevant information."""
    print(f"Searching for: {query}")

    # Get query embedding
    query_vec = asyncio.run(get_embedding(query))

    # Find most similar document
    best_match = None
    best_score = -1

    for doc in KNOWLEDGE_BASE:
        # In real app, you'd have pre-computed embeddings for docs
        doc_vec = asyncio.run(get_embedding(doc["text"]))
        score = cosine_similarity(query_vec, doc_vec)

        if score > best_score:
            best_score = score
            best_match = doc

    if best_match and best_score > 0.5:
        return f"Found relevant info: {best_match['text']}"
    else:
        return "No relevant information found in the knowledge base."


# 4. Create Agent
agent = Agent(
    name="Researcher",
    instructions="Answer questions based on the knowledge base. Use the search tool first.",
    tools=[search_knowledge_base],
    model=LLM_MODEL_LG,
)

# 5. Run Agent
if __name__ == "__main__":
    print("Testing RAG-like search...")
    result = Runner.run_sync(agent, "Is the Agents SDK free?")
    print(f"Response: {result.final_output}")
