"""LangChain wrappers for local llama.cpp servers using existing jet adapters."""

from __future__ import annotations

import logging
from typing import List

from jet.adapters.llama_cpp.config import EMBED_BASE_URL, EMBED_MODEL_LG
from jet.adapters.llama_cpp.embed_utils import embed as jet_embed

# Reuse existing jet adapters
from jet.adapters.llama_cpp.factory import get_embedding_client
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class LlamaCppEmbeddings(Embeddings):
    """
    A LangChain Embeddings wrapper that leverages jet.adapters.llama_cpp.embed_utils.

    This wrapper provides the standard LangChain interface while benefiting from:
    - Automatic batching and parallel execution via ThreadPoolExecutor
    - SQLite-based caching of embeddings
    - Input deduplication
    """

    base_url: str = EMBED_BASE_URL
    model_name: str = EMBED_MODEL_LG
    api_key: str = "not-needed"

    # We don't need to initialize a client here because jet_embed uses
    # the singleton client from factory.py internally.

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents using the high-performance jet embed utility."""
        if not texts:
            return []

        try:
            # jet_embed handles batching and parallelism
            # We request 'list' format to match LangChain's expected output type
            embeddings = jet_embed(
                text=texts,
                model=self.model_name,
                return_format="list",
                use_cache=False,
                show_progress=True,
            )

            # jet_embed returns np.ndarray if return_format="numpy", or list if "list"
            # Ensure we return a clean list of lists
            if hasattr(embeddings, "tolist"):
                return embeddings.tolist()
            return embeddings

        except Exception as e:
            logger.error(f"Error embedding documents via jet_utils: {e}")
            # Fallback to direct client call if jet_utils fails
            return self._fallback_embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query using the high-performance jet embed utility."""
        try:
            embedding = jet_embed(
                text=text,
                model=self.model_name,
                return_format="list",
                use_cache=True,
                show_progress=False,
            )

            if hasattr(embedding, "tolist"):
                return embedding.tolist()
            return embedding

        except Exception as e:
            logger.error(f"Error embedding query via jet_utils: {e}")
            return self._fallback_embed_query(text)

    def _fallback_embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Fallback method using direct OpenAI client if jet_utils is unavailable."""
        client = get_embedding_client(base_url=self.base_url, api_key=self.api_key)
        try:
            response = client.embeddings.create(input=texts, model=self.model_name)
            sorted_data = sorted(response.data, key=lambda x: x.index)
            return [item.embedding for item in sorted_data]
        except Exception as e:
            logger.error(f"Fallback embedding failed: {e}")
            raise

    def _fallback_embed_query(self, text: str) -> List[float]:
        """Fallback method for single query."""
        client = get_embedding_client(base_url=self.base_url, api_key=self.api_key)
        try:
            response = client.embeddings.create(input=[text], model=self.model_name)
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Fallback query embedding failed: {e}")
            raise
