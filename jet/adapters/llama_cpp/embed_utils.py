import atexit
import hashlib
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Union, overload

import numpy as np
from jet.adapters.llama_cpp.config import EMBED_MODEL
from jet.adapters.llama_cpp.factory import get_embedding_client
from jet.adapters.llama_cpp.types import LLAMACPP_EMBED_KEYS
from jet.models.embeddings.cache import EmbeddingCache
from openai import BadRequestError
from rich.console import Console
from rich.errors import LiveError
from rich.logging import RichHandler
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn

logger = logging.getLogger("llama_embed")
console = Console(stderr=True)
client = get_embedding_client()

_DEFAULT_MAX_WORKERS = 4
_DEFAULT_BATCH_SIZE = 64
_DEFAULT_TIMEOUT = 120.0
_CACHE_MAX_SIZE = 10000

_pool_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_cache_local = threading.local()


# --- Cache ---


def _get_cache() -> EmbeddingCache:
    """One cache per calling thread (sqlite3 connections are thread-bound)."""
    if not hasattr(_cache_local, "cache"):
        _cache_local.cache = EmbeddingCache(backend="sqlite", max_size=_CACHE_MAX_SIZE)
    return _cache_local.cache


def _cache_key(text: str, model: str) -> str:
    """Exact-text key. EmbeddingCache._generate_key lowercases and strips."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"exact:{model}:{digest}"


def reset_embed_cache() -> None:
    """Remove every cached embedding, for all models."""
    _get_cache().reset()


# --- Thread pool ---


def _get_executor(max_workers: int | None = None) -> ThreadPoolExecutor:
    """Lazily create and return the global embedding thread pool.

    ``max_workers`` only takes effect on the *first* call; later calls ignore it.
    ``None`` falls back to the size set by :func:`configure_embed_pool`.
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
                logger.info("Embedding pool created with %d workers", workers)
    return _executor


def configure_embed_pool(max_workers: int = _DEFAULT_MAX_WORKERS) -> None:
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
        logger.info("Embedding pool size set to %d", max_workers)


def shutdown_embed_pool(wait: bool = True) -> None:
    """Explicitly shut down the global pool (useful in tests / graceful shutdown)."""
    global _executor
    with _pool_lock:
        if _executor is not None:
            _executor.shutdown(wait=wait, cancel_futures=False)
            _executor = None
            logger.info("Embedding pool shut down")


# --- Public API ---


@overload
def embed(
    text: str,
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    prefix: str | None = None,
    use_cache: bool = False,
) -> Union[list[float], np.ndarray]: ...


@overload
def embed(
    text: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    max_workers: int | None = None,
    show_progress: bool = True,
    batch_size: int | None = _DEFAULT_BATCH_SIZE,
    progress_description: str = "Embedding texts",
    prefix: str | None = None,
    use_cache: bool = False,
) -> Union[list[list[float]], np.ndarray]: ...


def embed(
    text: Union[str, list[str]],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    max_workers: int | None = None,
    show_progress: bool = True,
    batch_size: int | None = _DEFAULT_BATCH_SIZE,
    progress_description: str = "Embedding texts",
    prefix: str | None = None,
    use_cache: bool = False,
) -> Union[list[float], list[list[float]], np.ndarray]:
    """Unified embedding interface for local or remote llama.cpp servers.

    - ``str`` input -> :func:`embed_single`
    - ``list[str]`` input -> :func:`embed_batch`

    For nomic-embed-text-v2-moe use ``prefix="search_document: "`` for documents
    and ``prefix="search_query: "`` for queries.
    """
    if isinstance(text, str):
        if prefix:
            text = f"{prefix}{text}"
        return embed_single(
            text=text, model=model, return_format=return_format, use_cache=use_cache
        )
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
            use_cache=use_cache,
        )
    raise TypeError(f"Unsupported input type: {type(text)}")


def embed_single(
    text: str,
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    return_format: Literal["numpy", "list"] = "numpy",
    timeout: float = _DEFAULT_TIMEOUT,
    use_cache: bool = False,
) -> Union[list[float], np.ndarray]:
    """Embed one text string via the ``/v1/embeddings`` endpoint."""
    cache = _get_cache() if use_cache else None
    key = _cache_key(text, model) if use_cache else ""
    embedding = cache.get(key) if cache is not None else None

    if embedding is None:
        c = client.with_options(timeout=timeout)
        response = c.embeddings.create(input=text, model=model)
        embedding = response.data[0].embedding
        if cache is not None:
            cache.set(key, embedding)

    if return_format == "list":
        return embedding
    return np.array(embedding, dtype=np.float32)


def embed_chunk(
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    timeout: float = _DEFAULT_TIMEOUT,
) -> list[list[float]]:
    """Embed a list of texts in a **single** batched API call.

    The timeout is enforced by the HTTP client (threads cannot be killed).
    Falls back to one-by-one calls ONLY if the server rejects batched input
    (HTTP 400). Timeouts, connection errors, etc. are raised to the caller.
    """
    c = client.with_options(timeout=timeout, max_retries=1)
    t0 = time.monotonic()
    try:
        response = c.embeddings.create(input=texts, model=model)
    except BadRequestError as e:
        logger.warning(
            "Server rejected batch of %d (%s); falling back to single calls",
            len(texts),
            e,
        )
        return [
            embed_single(t, model=model, return_format="list", timeout=timeout)
            for t in texts
        ]
    logger.debug("Batch of %d done in %.2fs", len(texts), time.monotonic() - t0)
    return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]


# --- Progress ---


class ProgressManager:
    """Thread-safe manager for one shared Rich Progress display.

    Every ``start()`` must be paired with exactly one ``stop()``, even when
    the display could not be created. The first caller owns the display;
    later callers add their totals to it and advance it.

    While the bar is visible, this module's logger is routed through the same
    Rich console, so log lines print ABOVE the bar instead of colliding with it.
    The original logger setup is restored when the bar stops.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._progress: Progress | None = None
        self._task_id: TaskID | None = None
        self._active_users = 0
        self._total = 0
        self._log_handler: logging.Handler | None = None
        self._saved_propagate: bool = True
        self._saved_level: int = logging.NOTSET

    def _attach_log_handler(self) -> None:
        """Send this module's logs through the progress console (idempotent)."""
        if self._log_handler is not None:
            return
        handler = RichHandler(
            console=console,
            show_time=False,
            show_level=False,
            show_path=False,
            markup=False,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._saved_propagate = logger.propagate
        self._saved_level = logger.level
        logger.addHandler(handler)
        logger.propagate = False
        self._log_handler = handler

    def _detach_log_handler(self) -> None:
        """Restore the logger exactly as it was before the bar started."""
        if self._log_handler is None:
            return
        logger.removeHandler(self._log_handler)
        logger.propagate = self._saved_propagate
        logger.setLevel(self._saved_level)
        self._log_handler = None

    def start(self, description: str = "Processing", total: int = 0) -> None:
        """Register a user; create the display if this is the first one."""
        with self._lock:
            self._active_users += 1
            self._total += total
            if self._active_users == 1:
                try:
                    progress = Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        BarColumn(),
                        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                        TextColumn("({task.completed}/{task.total} texts)"),
                        transient=True,
                        console=console,
                    )
                    progress.start()
                    self._progress = progress
                    self._task_id = progress.add_task(description, total=self._total)
                    self._attach_log_handler()
                except LiveError:
                    self._progress = None
                    self._task_id = None
                    logger.warning(
                        "Progress display unavailable (another live display active)"
                    )
            elif self._progress is not None and self._task_id is not None:
                self._progress.update(self._task_id, total=self._total)

    def advance(self, amount: int) -> None:
        """Move the shared bar forward by ``amount`` texts."""
        with self._lock:
            if self._progress is not None and self._task_id is not None:
                try:
                    self._progress.advance(self._task_id, amount)
                except Exception as e:
                    logger.debug("Progress update failed: %s", e)

    def stop(self) -> None:
        """Unregister a user; tear the display down when the last one leaves."""
        with self._lock:
            self._active_users = max(0, self._active_users - 1)
            if self._active_users == 0:
                if self._progress is not None:
                    try:
                        self._progress.stop()
                    except Exception as e:
                        logger.debug("Progress stop failed: %s", e)
                self._detach_log_handler()
                self._progress = None
                self._task_id = None
                self._total = 0


_global_progress_manager = ProgressManager()
_server_checked = False


def _check_server_once() -> None:
    """Ping the server on the first call only (includes connection setup)."""
    global _server_checked
    if _server_checked:
        return
    t0 = time.monotonic()
    client.models.list()
    _server_checked = True
    logger.info(
        "Server reachable (%.0f ms, first call)", (time.monotonic() - t0) * 1000
    )


# --- Batch execution and reporting ---


def _clock(ts: float) -> str:
    """Wall-clock time in a readable form, e.g. 21:05:12.481."""
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-3]


@dataclass(frozen=True)
class _BatchStat:
    """Timing record for one batch, written by the worker thread that ran it."""

    start_idx: int
    size: int
    thread: str
    t0: float
    t1: float
    w0: float = 0.0
    w1: float = 0.0


def _run_batch(
    start_idx: int,
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS,
    timeout: float,
    verbose: bool = True,
) -> tuple[list[list[float]], _BatchStat]:
    worker: str = threading.current_thread().name
    w0 = time.time()
    t0 = time.perf_counter()
    if verbose:
        logger.info(
            "[%s] START batch start=%d size=%d at %s",
            worker,
            start_idx,
            len(texts),
            _clock(w0),
        )
    embeddings: list[list[float]] = embed_chunk(texts, model=model, timeout=timeout)
    t1 = time.perf_counter()
    w1 = time.time()
    if verbose:
        logger.info(
            "[%s] DONE  batch start=%d size=%d at %s (%.2fs)",
            worker,
            start_idx,
            len(texts),
            _clock(w1),
            t1 - t0,
        )
    return embeddings, _BatchStat(
        start_idx=start_idx,
        size=len(texts),
        thread=worker,
        t0=t0,
        t1=t1,
        w0=w0,
        w1=w1,
    )


def _log_timeline(stats: list[_BatchStat], pool_size: int) -> None:
    """Log one row per batch (with a Gantt bar) and a parallelism verdict."""
    if not stats:
        return
    width = 40
    origin = min(s.t0 for s in stats)
    span = max(max(s.t1 for s in stats) - origin, 1e-9)
    lines = [
        "Batch timeline (offsets are seconds since the first batch started):",
        f"  {'worker':<14} {'idx':>5} {'started at':>12} {'+start':>7} "
        f"{'+end':>7} {'dur':>6}  timeline",
    ]
    for s in sorted(stats, key=lambda s: s.t0):
        a = int((s.t0 - origin) / span * width)
        b = max(a + 1, int((s.t1 - origin) / span * width))
        lines.append(
            f"  {s.thread:<14} {s.start_idx:>5} {_clock(s.w0):>12} "
            f"{s.t0 - origin:>7.2f} {s.t1 - origin:>7.2f} {s.t1 - s.t0:>6.2f}  "
            f"|{' ' * a}{'█' * (b - a)}{' ' * (width - b)}|"
        )
    first_end = min(s.t1 for s in stats)
    first_wave = [s for s in stats if s.t0 < first_end]
    workers_in_wave = {s.thread for s in first_wave}
    stagger = max(s.t0 for s in first_wave) - origin
    expected = min(pool_size, len(stats))
    ok = len(workers_in_wave) >= expected
    lines.append(
        f"  first wave: {len(workers_in_wave)}/{expected} workers were running "
        f"at the same time, start spread {stagger * 1000:.0f} ms -> "
        f"{'PARALLEL OK' if ok else 'NOT FULLY PARALLEL'}"
    )
    logger.info("\n".join(lines))


def _log_concurrency_report(
    stats: list[_BatchStat], wall_s: float, pool_size: int
) -> None:
    """Log how well the pool was used: per-thread load, peak and average overlap."""
    if not stats or wall_s <= 0:
        return
    per_thread: dict[str, list[_BatchStat]] = defaultdict(list)
    for s in stats:
        per_thread[s.thread].append(s)
    events = sorted([(s.t0, 1) for s in stats] + [(s.t1, -1) for s in stats])
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    busy_total = sum(s.t1 - s.t0 for s in stats)
    avg_concurrency = busy_total / wall_s
    utilization = avg_concurrency / pool_size * 100 if pool_size else 0.0
    lines = [
        f"Concurrency report: {len(stats)} batches, wall {wall_s:.2f}s, "
        f"pool={pool_size}, threads used={len(per_thread)}",
        f"  peak concurrency  : {peak}  (max batches running at once)",
        f"  avg concurrency   : {avg_concurrency:.2f}  (1.0 = no parallelism)",
        f"  pool utilization  : {utilization:.0f}%  (busy time / (pool x wall))",
        f"  speed-up vs serial: ~{avg_concurrency:.1f}x  "
        f"(serial would take ~{busy_total:.2f}s)",
    ]
    for name in sorted(per_thread):
        ts = per_thread[name]
        busy = sum(s.t1 - s.t0 for s in ts)
        lines.append(
            f"  {name:<14} batches={len(ts):<3} texts={sum(s.size for s in ts):<4} "
            f"busy={busy:.2f}s ({busy / wall_s * 100:.0f}%)"
        )
    logger.info("\n".join(lines))
    _log_timeline(stats, pool_size)


def _embed_batch_uncached(
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS,
    max_workers: int | None,
    show_progress: bool,
    batch_size: int | None,
    progress_description: str,
    request_timeout: float,
) -> list[list[float]]:
    """Dedupe, batch and embed on the shared pool, preserving input order."""
    try:
        _check_server_once()
    except Exception as e:
        logger.error("Server unreachable: %s", e)
        raise

    text_to_indices: dict[str, list[int]] = {}
    for idx, text in enumerate(texts):
        text_to_indices.setdefault(text, []).append(idx)
    unique_texts = sorted(text_to_indices, key=len, reverse=True)
    total_unique = len(unique_texts)
    total_texts = len(texts)
    if total_texts != total_unique:
        logger.info(
            "Deduped %d -> %d (removed %d duplicates)",
            total_texts,
            total_unique,
            total_texts - total_unique,
        )

    if batch_size is None or batch_size < 1:
        batch_size = 1
    batches = [
        (i, unique_texts[i : i + batch_size])
        for i in range(0, total_unique, batch_size)
    ]
    if show_progress:
        logger.info(
            "Embedding %d unique texts in %d batches (batch_size=%d)",
            total_unique,
            len(batches),
            batch_size,
        )

    embeddings: list[list[float] | None] = [None] * total_texts
    failed_batches: list[int] = []
    stats: list[_BatchStat] = []
    pool_size = 0
    if show_progress:
        _global_progress_manager.start(progress_description, total_unique)
    t_start = time.monotonic()
    try:
        executor = _get_executor(max_workers)
        pool_size = (
            getattr(executor, "_max_workers", None)
            or max_workers
            or _DEFAULT_MAX_WORKERS
        )
        future_to_info = {
            executor.submit(
                _run_batch,
                start_idx,
                batch_texts,
                model,
                request_timeout,
                show_progress,
            ): (start_idx, len(batch_texts))
            for start_idx, batch_texts in batches
        }
        for future in as_completed(future_to_info):
            start_idx, batch_len = future_to_info[future]
            try:
                batch_emb, stat = future.result()
                if len(batch_emb) != batch_len:
                    raise ValueError(
                        f"Expected {batch_len} embeddings, got {len(batch_emb)}"
                    )
                for offset, emb in enumerate(batch_emb):
                    unique_text = unique_texts[start_idx + offset]
                    for original_idx in text_to_indices[unique_text]:
                        embeddings[original_idx] = emb
                stats.append(stat)
                if show_progress:
                    _global_progress_manager.advance(batch_len)
            except Exception as e:
                logger.error(
                    "Batch at index %d (%d texts) failed: %s", start_idx, batch_len, e
                )
                failed_batches.append(start_idx)
    finally:
        if show_progress:
            _global_progress_manager.stop()

    wall_s = time.monotonic() - t_start
    if show_progress:
        logger.info(
            "Finished in %.2fs (%d failed batches)", wall_s, len(failed_batches)
        )
        _log_concurrency_report(stats, wall_s, pool_size)
    if failed_batches:
        raise RuntimeError(
            f"{len(failed_batches)} batch(es) failed at indices "
            f"{sorted(failed_batches)}; refusing to return misaligned results"
        )
    return embeddings


def embed_batch(
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    max_workers: int | None = None,
    show_progress: bool = True,
    return_format: Literal["numpy", "list"] = "numpy",
    batch_size: int | None = _DEFAULT_BATCH_SIZE,
    progress_description: str = "Embedding texts",
    request_timeout: float = _DEFAULT_TIMEOUT,
    use_cache: bool = False,
) -> Union[list[list[float]], np.ndarray]:
    """Embed many texts in input order; with ``use_cache``, only misses are sent.

    Raises:
        RuntimeError: If one or more batches failed.
    """
    if not texts:
        return np.array([]) if return_format == "numpy" else []

    options = dict(
        model=model,
        max_workers=max_workers,
        show_progress=show_progress,
        batch_size=batch_size,
        progress_description=progress_description,
        request_timeout=request_timeout,
    )
    if not use_cache:
        results = _embed_batch_uncached(texts, **options)
    else:
        cache = _get_cache()
        found: dict[str, list[float]] = {}
        misses: list[str] = []
        for text in dict.fromkeys(texts):  # unique, order kept
            hit = cache.get(_cache_key(text, model))
            if hit is None:
                misses.append(text)
            else:
                found[text] = hit
        logger.debug("Cache: %d hits, %d misses", len(found), len(misses))
        if misses:
            computed = _embed_batch_uncached(misses, **options)
            for text, embedding in zip(misses, computed):
                cache.set(_cache_key(text, model), embedding)
                found[text] = embedding
        results = [found[t] for t in texts]

    if return_format == "numpy":
        return np.array(results, dtype=np.float32)
    return results


def embed_stream(
    texts: list[str],
    model: LLAMACPP_EMBED_KEYS = EMBED_MODEL,
    max_workers: int | None = None,
    show_progress: bool = True,
    return_format: Literal["numpy", "list"] = "numpy",
    batch_size: int | None = _DEFAULT_BATCH_SIZE,
    progress_description: str = "Embedding texts",
    request_timeout: float = _DEFAULT_TIMEOUT,
    use_cache: bool = False,
) -> Iterator[Union[list[list[float]], np.ndarray]]:
    """Yield embeddings ``batch_size`` at a time, in input order.

    Texts are processed in windows of ``batch_size * pool size``, so the
    batches within a window run in parallel.
    """
    if not texts:
        return
    size = max(1, batch_size or 1)
    executor = _get_executor(max_workers)
    window = size * getattr(executor, "_max_workers", 1)

    if show_progress:
        _global_progress_manager.start(progress_description, len(texts))
    try:
        for start in range(0, len(texts), window):
            chunk = texts[start : start + window]
            results = embed_batch(
                chunk,
                model=model,
                max_workers=max_workers,
                show_progress=False,
                return_format=return_format,
                batch_size=size,
                request_timeout=request_timeout,
                use_cache=use_cache,
            )
            if show_progress:
                _global_progress_manager.advance(len(chunk))
            for i in range(0, len(chunk), size):
                yield results[i : i + size]
    finally:
        # Also runs if the caller stops iterating early and closes the generator
        if show_progress:
            _global_progress_manager.stop()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
    )
    query = "What is a giant panda?"
    docs = [
        "The giant panda is a bear species endemic to China.",
        "Python is a high-level programming language.",
        "Bears are carnivoran mammals of the family Ursidae.",
        "Machine learning is a subset of artificial intelligence.",
        "Pandas eat bamboo and live in mountainous regions.",
    ]
    print("Embedding query and documents...")
    query_embedding = embed(query, prefix="search_query: ", use_cache=True)
    doc_embeddings = embed(docs, prefix="search_document: ", use_cache=True)
    print(f"Shape of query_embedding: {np.shape(query_embedding)}")
    print(f"Shape of doc_embeddings: {np.shape(doc_embeddings)}")
    for batch in embed_stream(docs, batch_size=2, use_cache=True):
        print(f"Streamed batch: {np.shape(batch)}")
    shutdown_embed_pool()
