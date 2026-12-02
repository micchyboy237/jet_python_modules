import atexit
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal, Union, overload

import numpy as np
from jet.adapters.llama_cpp.config import EMBED_MODEL
from jet.adapters.llama_cpp.factory import get_embedding_client
from jet.adapters.llama_cpp.types import LLAMACPP_EMBED_KEYS
from rich.console import Console
from rich.errors import LiveError
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn

console = Console()
client = get_embedding_client()
_DEFAULT_MAX_WORKERS = 6
_pool_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None

# Thread-safe progress manager
_progress_manager_lock = threading.Lock()
_active_progress: Progress | None = None
_progress_users: int = 0


def _get_executor(max_workers: int | None = None) -> ThreadPoolExecutor:
    """Lazily initialize and return the global embedding thread pool.
    The pool is created on first use and reused for all subsequent calls.
    ``max_workers`` only takes effect on the *first* call; later calls ignore it.
    """
    global _executor
    if _executor is None:
        with _pool_lock:
            if _executor is None:
                workers = max_workers or _DEFAULT_MAX_WORKERS
                _executor = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="llama_embed",
                )
                atexit.register(_executor.shutdown, wait=True, cancel_futures=False)
    return _executor


def configure_embed_pool(max_workers: int = 6) -> None:
    """Set the global pool size before the first ``embed_batch`` call.
    Raises:
        RuntimeError: If the pool has already been initialized.
    """
    global _DEFAULT_MAX_WORKERS
    with _pool_lock:
        if _executor is not None:
            raise RuntimeError(
                "Cannot reconfigure pool after first use. "
                "Call configure_embed_pool() before any embed() calls."
            )
        _DEFAULT_MAX_WORKERS = max_workers


def shutdown_embed_pool(wait: bool = True) -> None:
    """Explicitly shut down the global pool (useful in tests / graceful shutdown)."""
    global _executor
    with _pool_lock:
        if _executor is not None:
            _executor.shutdown(wait=wait, cancel_futures=False)
            _executor = None


@overload
def embed(
    text: str,
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    prefix: str | None = None,
) -> Union[list[float], np.ndarray]: ...


@overload
def embed(
    text: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    max_workers: int = 6,
    show_progress: bool = True,
    batch_size: int | None = 64,
    progress_description: str = "Embedding texts",
    prefix: str | None = None,
) -> Union[list[list[float]], np.ndarray]: ...


def embed(
    text: Union[str, list[str]],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    max_workers: int = 6,
    show_progress: bool = True,
    batch_size: int | None = 64,
    progress_description: str = "Embedding texts",
    prefix: str | None = None,
) -> Union[list[float], list[list[float]], np.ndarray]:
    """Unified embedding interface for local or remote llama.cpp servers.
    - ``str`` input → uses :func:`embed_single`
    - ``list[str]`` input → uses :func:`embed_batch`
    Remote Optimization Notes:
        - Default ``batch_size=64`` amortizes network RTT over more texts per request.
        - Default ``max_workers=6`` prevents TCP connection saturation on WiFi/LAN.
        - For wired gigabit connections, increase ``batch_size`` to 128 and
          ``max_workers`` to 8 via :func:`configure_embed_pool`.
    """
    if isinstance(text, str):
        if prefix:
            text = f"{prefix}{text}"
        return embed_single(text=text, model=model, return_format=return_format)
    if isinstance(text, list):
        if prefix:
            text = [f"{prefix}{t}" for t in text]
        return embed_batch(
            texts=text,
            model=model,
            max_workers=max_workers,
            show_progress=show_progress,
            return_format=return_format,
            batch_size=batch_size,
            progress_description=progress_description,
        )
    raise TypeError(f"Unsupported input type: {type(text)}")


def embed_single(
    text: str,
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
) -> Union[list[float], np.ndarray]:
    """Embed one text string via the ``/v1/embeddings`` endpoint."""
    response = client.embeddings.create(input=text, model=model)
    embedding = response.data[0].embedding
    if return_format == "list":
        return embedding
    return np.array(embedding, dtype=np.float32)


def embed_chunk(
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
) -> list[list[float]]:
    """Embed a list of texts in a **single** batched API call.
    Falls back to sequential single-text calls if the server rejects
    batched input (e.g., some older llama.cpp builds).
    """
    try:
        response = client.embeddings.create(input=texts, model=model)
        sorted_data = sorted(response.data, key=lambda d: d.index)
        return [d.embedding for d in sorted_data]
    except Exception:
        return [embed_single(t, model=model, return_format="list") for t in texts]


_progress_lock = threading.Lock()


class ProgressManager:
    """Thread-safe manager for Rich Progress displays.

    Ensures only one Progress display is active at a time across all threads.
    Multiple callers can register/unregister, but only the first caller
    actually starts/stops the display.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._progress: Progress | None = None
        self._task_id: TaskID | None = None
        self._active_users = 0
        self._description = ""
        self._total = 0

    def start(
        self, description: str = "Processing", total: int = 0
    ) -> tuple[Progress | None, TaskID | None]:
        """Register a user and start progress display if not already active.

        Returns:
            Tuple of (Progress instance or None, TaskID or None)
        """
        with self._lock:
            self._active_users += 1

            # First user creates and starts the progress display
            if self._active_users == 1:
                self._description = description
                self._total = total
                try:
                    self._progress = Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        BarColumn(),
                        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                        TextColumn("({task.completed}/{task.total} texts)"),
                        transient=True,
                    )
                    self._progress.start()
                    self._task_id = self._progress.add_task(description, total=total)
                    return self._progress, self._task_id
                except LiveError:
                    # Another live display is active (external to our system)
                    # Decrement user count and return None
                    self._active_users -= 1
                    console.print(
                        "[yellow]⚠️  Progress display unavailable (another live display active)[/yellow]"
                    )
                    return None, None
            else:
                # Subsequent users just get None - they'll update via the shared progress
                return None, None

    def update(self, completed: int) -> None:
        """Update progress completion count."""
        with self._lock:
            if self._progress is not None and self._task_id is not None:
                try:
                    self._progress.update(self._task_id, completed=completed)
                except Exception:
                    pass  # Silently ignore update errors

    def stop(self) -> None:
        """Unregister a user and stop progress display if last user."""
        with self._lock:
            self._active_users -= 1

            # Last user stops the progress display
            if self._active_users == 0 and self._progress is not None:
                try:
                    self._progress.stop()
                except Exception:
                    pass
                finally:
                    self._progress = None
                    self._task_id = None


# Global progress manager instance
_global_progress_manager = ProgressManager()


def embed_batch(
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    max_workers: int = 6,
    show_progress: bool = True,
    return_format: Literal["numpy", "list"] = "numpy",
    batch_size: int | None = 64,
    progress_description: str = "Embedding texts",
    request_timeout: float = 120.0,
) -> Union[list[list[float]], np.ndarray]:
    """Embed multiple texts in parallel using the global thread pool + batching.
    Optimized for remote llama.cpp servers (Mac M1 client → Windows PC server):
        - Larger default ``batch_size`` (64) amortizes network round-trip latency.
        - Global pool enforces a hard concurrency ceiling across all callers.
        - Connectivity check before processing avoids silent hangs.
        - Per-batch progress updates eliminate "stuck at 0%" perception.
        - Request timeout prevents indefinite blocking on network failures.
    Args:
        texts: List of text strings to embed.
        model: Model identifier. Defaults to ``EMBED_MODEL`` from config.
        max_workers: Hint for pool size (only used on first call).
        show_progress: Whether to show a Rich progress bar.
        return_format: ``"numpy"`` or ``"list"``.
        batch_size: Number of texts per API batch (default 64).
        progress_description: Description shown in the progress bar.
        request_timeout: Seconds to wait per batch before raising ``TimeoutError``.
    Returns:
        Embeddings as a numpy array or list of lists.
    """
    if not texts:
        return np.array([]) if return_format == "numpy" else []

    if show_progress:
        console.print("[dim]Connecting to embedding server...[/dim]")
        start_time = time.monotonic()
        try:
            client.models.list()
            elapsed = time.monotonic() - start_time
            console.print(f"[green]Server reachable ({elapsed:.0f}ms RTT)[/green]")
        except Exception as e:
            console.print(
                f"[red]Server unreachable: {e}. Check network/server status.[/red]"
            )
            raise

    text_to_indices: dict[str, list[int]] = {}
    for idx, text in enumerate(texts):
        text_to_indices.setdefault(text, []).append(idx)
    unique_texts = list(text_to_indices.keys())
    total_unique = len(unique_texts)
    total_texts = len(texts)
    deduped_count = total_texts - total_unique
    if deduped_count > 0:
        console.print(
            f"[yellow]Deduped: {total_texts} → {total_unique} "
            f"(removed {deduped_count} duplicates)[/yellow]"
        )

    if batch_size is None or batch_size <= 1:
        batch_size = 1

    progress: Progress | None = None
    task_id: TaskID | None = None

    if show_progress:
        progress, task_id = _global_progress_manager.start(
            progress_description, total_unique
        )

    embeddings: list[list[float] | None] = [None] * total_texts
    batches = [
        (i, unique_texts[i : i + batch_size])
        for i in range(0, total_unique, batch_size)
    ]
    executor = _get_executor(max_workers)
    future_to_info = {
        executor.submit(embed_chunk, batch_texts, model): (start_idx, len(batch_texts))
        for start_idx, batch_texts in batches
    }

    completed_count = 0
    for future in as_completed(future_to_info):
        start_idx, batch_len = future_to_info[future]
        try:
            batch_emb = future.result(timeout=request_timeout)
            for offset, emb in enumerate(batch_emb):
                unique_text = unique_texts[start_idx + offset]
                for original_idx in text_to_indices[unique_text]:
                    embeddings[original_idx] = emb
            completed_count += batch_len
            if show_progress and progress is not None and task_id is not None:
                with _progress_lock:
                    _global_progress_manager.update(completed_count)
        except TimeoutError:
            console.print(
                f"[red]Timeout after {request_timeout}s for batch at index "
                f"{start_idx}. Check server load/network.[/red]"
            )
        except Exception as e:
            console.print(
                f"[red]Error in batch starting at index {start_idx} "
                f"({batch_len} texts): {e}[/red]"
            )

    if show_progress:
        _global_progress_manager.stop()

    valid_embeddings = [e for e in embeddings if e is not None]
    if len(valid_embeddings) != total_texts:
        console.print(
            f"[yellow]Warning: Only {len(valid_embeddings)}/{total_texts} "
            f"texts embedded successfully[/yellow]"
        )

    if return_format == "numpy":
        return np.array(valid_embeddings, dtype=np.float32)
    return valid_embeddings


if __name__ == "__main__":
    query = "What is a giant panda?"
    docs = [
        "The giant panda is a bear species endemic to China.",
        "Python is a high-level programming language.",
        "Bears are carnivoran mammals of the family Ursidae.",
        "Machine learning is a subset of artificial intelligence.",
        "Pandas eat bamboo and live in mountainous regions.",
    ]
    print("Embedding query and documents...")
    query_embedding = embed(query)
    doc_embeddings = embed(docs)
    print(f"Shape of query_embedding: {np.shape(query_embedding)}")
    print(f"Shape of doc_embeddings: {np.shape(doc_embeddings)}")
    shutdown_embed_pool()
