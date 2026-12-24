import os
from collections.abc import Callable, Iterator
from typing import Literal, Union

import numpy as np
from jet.adapters.llama_cpp.config import EMBED_MODEL
from jet.adapters.llama_cpp.embed_utils import (
    embed_batch,
    embed_single,
    embed_stream,
    reset_embed_cache,
)
from jet.adapters.llama_cpp.model_utils import get_model_ctx_embd_size
from jet.adapters.llama_cpp.token_utils import count_tokens
from jet.adapters.llama_cpp.types import (
    LLAMACPP_EMBED_KEYS,
    GenerateEmbeddingsReturnType,
)
from jet.adapters.llama_cpp.utils import resolve_model_key
from jet.logger import CustomLogger
from jet.models.embeddings.utils import calculate_dynamic_batch_size


class InputTooLargeError(ValueError):
    """Custom exception for inputs exceeding the maximum allowed length."""

    def __init__(self, long_input_indexes: list[int], max_input_length: int):
        self.long_input_indexes = long_input_indexes
        self.max_input_length = max_input_length
        super().__init__(
            f"Inputs at indexes {long_input_indexes} are too long (> {max_input_length} tokens). "
            "Please reduce input size or increase server physical batch size."
        )


class LlamacppEmbedding:
    """Configured wrapper around ``embed_utils``.

    Batching, parallelism, streaming and caching all live in ``embed_utils``.
    This class holds defaults and checks input lengths.

    Args:
        model: Embedding model identifier or alias, resolved via
            ``resolve_model_key``.
        base_url: Accepted for compatibility. Requests use the client in
            ``embed_utils`` (configured by ``LLAMA_CPP_EMBED_URL``).
        max_retries: Accepted for compatibility; not used.
        use_cache: Whether to cache embeddings by default.
        use_dynamic_batch_sizing: Calculate batch size from token counts.
        verbose: Enable informational and debug logging.
        max_workers: Thread pool size (applies when the pool is first created).
        logger: Optional custom logger.
    """

    def __init__(
        self,
        model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
        base_url: str | None = os.getenv("LLAMA_CPP_EMBED_URL"),
        max_retries: int = 3,
        use_cache: bool = False,
        use_dynamic_batch_sizing: bool = False,
        verbose: bool = True,
        max_workers: int = 6,
        logger: CustomLogger | None = None,
    ):
        if not base_url:
            raise ValueError(
                "base_url must be provided. Set the LLAMA_CPP_EMBED_URL environment variable or pass base_url explicitly."
            )
        self.model = resolve_model_key(model)
        self.max_retries = max_retries
        self.use_cache = use_cache
        self.use_dynamic_batch_sizing = use_dynamic_batch_sizing
        self.verbose = verbose
        self.max_workers = max_workers
        self._logger = logger or CustomLogger()

    def _resolve_cache(self, use_cache: bool | None) -> bool:
        return self.use_cache if use_cache is None else use_cache

    def _prepare_batch_size(
        self,
        texts: list[str],
        batch_size: int,
        max_input_length: int | None,
        use_dynamic_batch_sizing: bool | None,
    ) -> int:
        """Check token lengths and return the batch size to use."""
        if use_dynamic_batch_sizing is None:
            use_dynamic_batch_sizing = self.use_dynamic_batch_sizing

        sizes = get_model_ctx_embd_size(self.model)
        max_length = max_input_length if max_input_length is not None else sizes["ctx"]
        if max_length <= 0:
            max_length = 512

        token_counts = count_tokens(texts, model=self.model, prevent_total=True)
        long_inputs = [i for i, n in enumerate(token_counts) if n > max_length]
        if long_inputs:
            raise InputTooLargeError(long_inputs, max_length)

        if use_dynamic_batch_sizing:
            batch_size = calculate_dynamic_batch_size(
                token_counts=token_counts,
                embedding_size=sizes["embd_dims"],
                context_size=sizes["ctx"],
            )
            if self.verbose:
                self._logger.debug(f"Dynamic batch size: {batch_size}")
        return batch_size

    def __call__(
        self,
        inputs: str | list[str],
        return_format: Literal["numpy", "list"] = "numpy",
        batch_size: int = 32,
        show_progress: bool = True,
        use_cache: bool | None = None,
        use_dynamic_batch_sizing: bool | None = None,
    ) -> GenerateEmbeddingsReturnType:
        """Make the instance callable, equivalent to get_embeddings."""
        return self.get_embeddings(
            inputs,
            return_format=return_format,
            batch_size=batch_size,
            show_progress=show_progress,
            use_cache=use_cache,
            use_dynamic_batch_sizing=use_dynamic_batch_sizing,
        )

    def embed(
        self,
        inputs: str | list[str],
        return_format: Literal["numpy", "list"] = "numpy",
        batch_size: int = 32,
        show_progress: bool = True,
        max_input_length: int | None = None,
        use_cache: bool | None = None,
        use_dynamic_batch_sizing: bool | None = None,
    ) -> GenerateEmbeddingsReturnType:
        return self.get_embeddings(
            inputs,
            return_format=return_format,
            batch_size=batch_size,
            show_progress=show_progress,
            max_input_length=max_input_length,
            use_cache=use_cache,
            use_dynamic_batch_sizing=use_dynamic_batch_sizing,
        )

    def get_embeddings(
        self,
        inputs: str | list[str],
        return_format: Literal["numpy", "list"] = "numpy",
        batch_size: int = 32,
        show_progress: bool = True,
        max_input_length: int | None = None,
        use_cache: bool | None = None,
        use_dynamic_batch_sizing: bool | None = None,
    ) -> GenerateEmbeddingsReturnType:
        dynamic = (
            self.use_dynamic_batch_sizing
            if use_dynamic_batch_sizing is None
            else use_dynamic_batch_sizing
        )
        texts = [inputs] if isinstance(inputs, str) else inputs
        # Token counting is only done when a feature that needs it is requested
        if texts and (dynamic or max_input_length is not None):
            batch_size = self._prepare_batch_size(
                texts, batch_size, max_input_length, dynamic
            )

        if isinstance(inputs, str):
            return embed_single(
                text=inputs,
                model=self.model,
                return_format=return_format,
                use_cache=self._resolve_cache(use_cache),
            )
        return embed_batch(
            texts=inputs,
            model=self.model,
            max_workers=self.max_workers,
            show_progress=show_progress,
            return_format=return_format,
            batch_size=batch_size,
            use_cache=self._resolve_cache(use_cache),
        )

    def get_embedding_function(
        self,
        return_format: Literal["numpy", "list"] = "numpy",
        batch_size: int = 32,
        show_progress: bool = True,
        use_cache: bool | None = None,
        use_dynamic_batch_sizing: bool | None = None,
    ) -> Callable[[str | list[str]], GenerateEmbeddingsReturnType]:
        """Return a callable with these settings bound."""

        def embedding_function(
            inputs: str | list[str],
        ) -> GenerateEmbeddingsReturnType:
            return self.get_embeddings(
                inputs,
                return_format=return_format,
                batch_size=batch_size,
                show_progress=show_progress,
                use_cache=use_cache,
                use_dynamic_batch_sizing=use_dynamic_batch_sizing,
            )

        return embedding_function

    def get_embeddings_stream(
        self,
        inputs: str | list[str],
        return_format: Literal["numpy", "list"] = "numpy",
        batch_size: int = 32,
        show_progress: bool = True,
        max_input_length: int | None = None,
        use_cache: bool | None = None,
        use_dynamic_batch_sizing: bool | None = None,
    ) -> Iterator[GenerateEmbeddingsReturnType]:
        """Yield embeddings batch by batch, in input order.

        Raises:
            ValueError: If inputs are empty or contain a blank string.
            InputTooLargeError: If an input exceeds the token limit.
        """
        texts = [inputs] if isinstance(inputs, str) else inputs
        if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError(
                "inputs must be a non-empty string or list of non-empty strings"
            )
        batch_size = self._prepare_batch_size(
            texts, batch_size, max_input_length, use_dynamic_batch_sizing
        )
        yield from embed_stream(
            texts,
            model=self.model,
            max_workers=self.max_workers,
            show_progress=show_progress,
            return_format=return_format,
            batch_size=batch_size,
            use_cache=self._resolve_cache(use_cache),
        )

    def transform_data(
        self,
        embeddings: list[float] | np.ndarray,
        truncate_dim: int | None = None,
    ) -> np.ndarray:
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings, dtype=np.float32)
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        if truncate_dim is not None and embeddings.shape[-1] > truncate_dim:
            embeddings = embeddings[..., :truncate_dim]
        return embeddings

    def reset_cache(self, force: bool = False) -> "LlamacppEmbedding":
        """Clear all cached embeddings, for every model.

        Args:
            force: Reserved for future use.

        Returns:
            self (for method chaining)
        """
        reset_embed_cache()
        if self.verbose:
            self._logger.info("Embedding cache reset")
        return self

    def embed_parallel(
        self,
        inputs: list[str],
        show_progress: bool = True,
        return_format: Literal["numpy", "list"] = "numpy",
        batch_size: int | None = 32,
        progress_description: str = "Embedding texts",
    ) -> Union[list[list[float]], np.ndarray]:
        """Embed multiple texts in parallel using this instance's settings."""
        return embed_batch(
            texts=inputs,
            model=self.model,
            max_workers=self.max_workers,
            show_progress=show_progress,
            return_format=return_format,
            batch_size=batch_size,
            progress_description=progress_description,
            use_cache=self.use_cache,
        )
