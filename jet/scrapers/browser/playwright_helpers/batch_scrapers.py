import asyncio
import base64
import os
import shutil
import sys
from typing import AsyncIterator, Iterator, List, Optional

from fake_useragent import UserAgent
from jet.cache.redis.utils import RedisCache
from jet.logger import logger
from jet.scrapers.browser.config import PLAYWRIGHT_CHROMIUM_EXECUTABLE
from jet.utils.inspect_utils import get_entry_file_dir
from playwright.async_api import BrowserContext
from playwright.async_api import async_playwright
from playwright_stealth import Stealth
from tqdm.asyncio import tqdm_asyncio

from jet.scrapers.browser.playwright_helpers.cloudflare import auto_solve_cloudflare
from jet.scrapers.browser.playwright_helpers.config import CHROMIUM_GPU_ARGS
from jet.scrapers.browser.playwright_helpers.scrolling import scroll_to_bottom
from jet.scrapers.browser.playwright_helpers.types import (
    REDIS_CONFIG,
    ScrapeResult,
    ScrollMode,
    ScrollStrategy,
)

cache = RedisCache(config=REDIS_CONFIG)


async def _scrape_single_url(
    context: BrowserContext,
    url: str,
    *,
    scroll_strategy: ScrollStrategy = "until_stable",
    scroll_max_attempts: int = 15,
    scroll_delay_ms: int = 1400,
    scroll_timeout_ms: int = 45000,
    timeout: Optional[float] = 10000,
    max_retries: int = 1,
    with_screenshot: bool = True,
    scroll_mode: ScrollMode = "increment",
    wait_for_js: bool = True,
    use_cache: bool = False,
    auto_solve_cloudflare_flag: bool = False,
    fast_mode: bool = False,
) -> ScrapeResult:
    """Scrape a single URL with full feature set."""
    cache_key = f"html:{url}"
    if use_cache:
        cached_content = cache.get(cache_key)
        if cached_content:
            logger.debug(f"Retrieved cached content for {url}")
            screenshot = None
            if with_screenshot and "screenshot" in cached_content:
                try:
                    screenshot = base64.b64decode(cached_content["screenshot"])
                except Exception as e:
                    logger.error(
                        f"Failed to decode cached screenshot for {url}: {str(e)}"
                    )
            return {
                "url": url,
                "status": "completed",
                "html": cached_content["content"],
                "screenshot": screenshot,
            }
    attempt = 0
    page = None
    try:
        while attempt <= max_retries:
            try:
                page = await context.new_page()
                logger.debug(f"Navigating to {url}, attempt {attempt + 1}")
                if fast_mode:
                    await page.goto(url, timeout=timeout, wait_until="commit")
                else:
                    await page.goto(url, timeout=timeout, wait_until="domcontentloaded")
                    if auto_solve_cloudflare_flag:
                        await auto_solve_cloudflare(page)
                    if wait_for_js:
                        logger.debug(f"Waiting for JS content on {url}")
                        await page.wait_for_timeout(3500)
                    if scroll_strategy != "none":
                        await scroll_to_bottom(
                            page,
                            strategy=scroll_strategy,
                            max_attempts=scroll_max_attempts,
                            delay_ms=scroll_delay_ms,
                            mode=scroll_mode,
                            overall_timeout_ms=scroll_timeout_ms,
                        )
                html_content = await page.content()
                screenshot = None
                if with_screenshot:
                    screenshot = await page.screenshot(full_page=True)
                if use_cache:
                    cache_data = {"content": html_content}
                    if screenshot:
                        cache_data["screenshot"] = base64.b64encode(screenshot).decode(
                            "utf-8"
                        )
                        logger.debug(
                            f"Encoded screenshot for {url}, length: {len(cache_data['screenshot'])}"
                        )
                    cache.set(cache_key, cache_data, ttl=3600)
                    logger.debug(f"Cached content for {url}")
                return {
                    "url": url,
                    "status": "completed",
                    "html": html_content,
                    "screenshot": screenshot,
                }
            except Exception as e:
                logger.error(
                    f"Error fetching {url}: {str(e)} (Attempt {attempt + 1}/{max_retries + 1})"
                )
                if attempt == max_retries:
                    logger.debug(f"Max retries reached for {url}")
                    return {
                        "url": url,
                        "status": "failed_no_html",
                        "html": None,
                        "screenshot": None,
                    }
                attempt += 1
                try:
                    await asyncio.wait_for(asyncio.sleep(2**attempt), timeout=10.0)
                except asyncio.CancelledError:
                    logger.info(f"Retry delay for {url} cancelled")
                    raise
                except asyncio.TimeoutError:
                    logger.warning(f"Retry delay timeout for {url}")
                    return {
                        "url": url,
                        "status": "failed_no_html",
                        "html": None,
                        "screenshot": None,
                    }
    except asyncio.CancelledError:
        logger.info(f"Scrape task for {url} cancelled")
        if page:
            try:
                await asyncio.wait_for(page.close(), timeout=5.0)
            except (
                asyncio.CancelledError,
                asyncio.TimeoutError,
                RuntimeError,
            ) as e:
                logger.debug(
                    f"Failed to close page for {url} during cancellation: {str(e)}"
                )
        raise
    except Exception as e:
        logger.error(f"Unexpected error in scrape_url for {url}: {str(e)}")
        return {"url": url, "status": "failed_error", "html": None, "screenshot": None}
    finally:
        if page:
            try:
                await asyncio.wait_for(page.close(), timeout=5.0)
            except (
                asyncio.CancelledError,
                asyncio.TimeoutError,
                RuntimeError,
            ) as e:
                logger.debug(f"Failed to close page for {url}: {str(e)}")


async def ascrape_urls(
    urls: List[str],
    num_parallel: int = 10,
    limit: Optional[int] = None,
    show_progress: bool = False,
    timeout: Optional[float] = 10000,
    max_retries: int = 1,
    with_screenshot: bool = True,
    scroll_strategy: ScrollStrategy = "until_stable",
    scroll_max_attempts: int = 15,
    scroll_delay_ms: int = 1400,
    scroll_mode: ScrollMode = "increment",
    headless: bool = True,
    wait_for_js: bool = True,
    use_cache: bool = False,
    context: Optional[BrowserContext] = None,
    auto_solve_cloudflare: bool = False,
    fast_mode: bool = False,
) -> AsyncIterator[ScrapeResult]:
    """
    Asynchronously scrape a list of URLs with parallel execution.
    (Docstring unchanged from the original module.)
    """
    semaphore = asyncio.Semaphore(num_parallel)
    completed_count = 0
    tasks = []

    def yield_cached(url: str, cached_data: dict) -> ScrapeResult:
        screenshot = None
        if with_screenshot and "screenshot" in cached_data:
            try:
                screenshot = base64.b64decode(cached_data["screenshot"])
            except Exception as e:
                logger.error(f"Failed to decode cached screenshot for {url}: {e}")
        logger.debug(f"Cache hit for {url}")
        return {
            "url": url,
            "status": "completed",
            "html": cached_data["content"],
            "screenshot": screenshot,
        }

    async def sem_fetch_and_yield(
        url: str, context: BrowserContext, pbar=None
    ) -> List[ScrapeResult]:
        results = []
        results.append(
            {"url": url, "status": "started", "html": None, "screenshot": None}
        )
        async with semaphore:
            try:
                result = await _scrape_single_url(
                    context,
                    url,
                    timeout=timeout,
                    max_retries=max_retries,
                    with_screenshot=with_screenshot,
                    wait_for_js=wait_for_js,
                    use_cache=False,
                    scroll_strategy=scroll_strategy,
                    scroll_max_attempts=scroll_max_attempts,
                    scroll_delay_ms=scroll_delay_ms,
                    scroll_mode=scroll_mode,
                    auto_solve_cloudflare_flag=auto_solve_cloudflare,
                    fast_mode=fast_mode,
                )
                if pbar:
                    pbar.update(1)
                results.append(result)
            except Exception as e:
                logger.error(f"Exception while scraping {url}: {str(e)}")
                if pbar:
                    pbar.update(1)
                results.append(
                    {
                        "url": url,
                        "status": "failed_error",
                        "html": None,
                        "screenshot": None,
                    }
                )
        return results

    owns_context = context is None
    playwright_instance = None
    browser = None
    try:
        if owns_context:
            playwright_instance = await async_playwright().start()
            ua = UserAgent()
            traces_dir = f"{get_entry_file_dir()}/playwright/traces"
            os.makedirs(traces_dir, exist_ok=True)
            if fast_mode:
                logger.debug(
                    "ascrape_urls: launching fast mode browser (JS disabled, non-persistent)"
                )
                browser = await playwright_instance.chromium.launch(
                    headless=headless,
                    executable_path=PLAYWRIGHT_CHROMIUM_EXECUTABLE,
                    traces_dir=traces_dir,
                    args=CHROMIUM_GPU_ARGS,
                )
                context = await browser.new_context(
                    user_agent=ua.random, java_script_enabled=False
                )
            else:
                generated_dir = os.path.join(get_entry_file_dir(), "generated")
                user_data_dir = os.path.join(generated_dir, "browser_context")
                shutil.rmtree(user_data_dir, ignore_errors=True)
                logger.log(
                    f"Launching persistent context at: {user_data_dir}",
                    colors=["GRAY", "DEBUG"],
                )
                context = await playwright_instance.chromium.launch_persistent_context(
                    user_data_dir=user_data_dir,
                    headless=headless,
                    executable_path=PLAYWRIGHT_CHROMIUM_EXECUTABLE,
                    user_agent=ua.random,
                    viewport={"width": 1440, "height": 900, "deviceScaleFactor": 0.9},
                    traces_dir=traces_dir,
                    args=CHROMIUM_GPU_ARGS,
                )
                stealth = Stealth()
                try:
                    await stealth.apply_stealth_async(context)
                    logger.log(
                        "Stealth evasions applied successfully to persistent context",
                        colors=["GREEN", "SUCCESS"],
                    )
                except Exception as e:
                    logger.log(
                        f"Failed to apply stealth to persistent context: {e}",
                        colors=["RED", "ERROR"],
                    )
            logger.debug("ascrape_urls: launched a fresh browser/context (not reused)")
        else:
            logger.debug("ascrape_urls: reusing externally-provided browser context")

        urls_to_scrape = []
        for url in urls:
            if use_cache:
                cache_key = f"html:{url}"
                cached = cache.get(cache_key)
                if cached:
                    yield yield_cached(url, cached)
                    completed_count += 1
                    if limit and completed_count >= limit:
                        return
                    continue
            urls_to_scrape.append(url)

        if not urls_to_scrape:
            return

        desc = f"Scraping URLs ({num_parallel} max active)"
        if show_progress:
            with tqdm_asyncio(
                total=len(urls_to_scrape),
                desc=desc,
                file=sys.stdout,
                mininterval=0.1,
            ) as pbar:
                tasks = [
                    asyncio.create_task(sem_fetch_and_yield(url, context, pbar))
                    for url in urls_to_scrape
                ]
                for task in asyncio.as_completed(tasks):
                    result_list = await task
                    for item in result_list:
                        if item["status"] == "started":
                            continue
                        yield item
                        if item["status"] == "completed":
                            completed_count += 1
                            if limit and completed_count >= limit:
                                for t in tasks:
                                    if not t.done():
                                        t.cancel()
                                await asyncio.gather(*tasks, return_exceptions=True)
                                return
        else:
            tasks = [
                asyncio.create_task(sem_fetch_and_yield(url, context, None))
                for url in urls_to_scrape
            ]
            for task in asyncio.as_completed(tasks):
                result_list = await task
                for item in result_list:
                    if item["status"] == "started":
                        continue
                    yield item
                    if item["status"] == "completed":
                        completed_count += 1
                        if limit and completed_count >= limit:
                            return
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if owns_context:
            if context:
                try:
                    await asyncio.wait_for(context.close(), timeout=5.0)
                except Exception as e:
                    logger.debug(f"Error closing self-owned context: {e}")
            if browser:
                try:
                    await asyncio.wait_for(browser.close(), timeout=5.0)
                except Exception as e:
                    logger.debug(f"Error closing self-owned browser: {e}")
            if playwright_instance:
                try:
                    await playwright_instance.stop()
                except Exception as e:
                    logger.debug(f"Error stopping self-owned playwright instance: {e}")
        else:
            logger.debug("ascrape_urls: leaving externally-provided context open")


def scrape_urls(
    urls: List[str],
    num_parallel: int = 10,
    limit: Optional[int] = None,
    show_progress: bool = False,
    timeout: Optional[float] = 10000,
    max_retries: int = 1,
    with_screenshot: bool = True,
    scroll_strategy: ScrollStrategy = "until_stable",
    scroll_max_attempts: int = 15,
    scroll_delay_ms: int = 1400,
    scroll_mode: ScrollMode = "increment",
    headless: bool = True,
    wait_for_js: bool = True,
    use_cache: bool = False,
    context: Optional[BrowserContext] = None,
    auto_solve_cloudflare: bool = False,
    fast_mode: bool = False,
) -> Iterator[ScrapeResult]:
    """
    Synchronously scrape a list of URLs using Playwright with parallel execution.
    (Docstring unchanged from the original module.)
    """
    async def run_scrape() -> List[ScrapeResult]:
        results = []
        async for result in ascrape_urls(
            urls=urls,
            num_parallel=num_parallel,
            limit=limit,
            show_progress=show_progress,
            timeout=timeout,
            max_retries=max_retries,
            with_screenshot=with_screenshot,
            scroll_strategy=scroll_strategy,
            scroll_max_attempts=scroll_max_attempts,
            scroll_delay_ms=scroll_delay_ms,
            scroll_mode=scroll_mode,
            headless=headless,
            wait_for_js=wait_for_js,
            use_cache=use_cache,
            context=context,
            auto_solve_cloudflare=auto_solve_cloudflare,
            fast_mode=fast_mode,
        ):
            results.append(result)
        return results

    loop = asyncio.get_event_loop()
    if loop.is_running:
        logger.warning(
            "Cannot run synchronous scraping in an already running event loop."
        )
        raise RuntimeError("Synchronous scraping requires a non-running event loop.")
    try:
        results = loop.run_until_complete(run_scrape())
        for result in results:
            yield result
    except Exception as e:
        logger.error(f"Error in synchronous URL scraping: {str(e)}")
        raise
