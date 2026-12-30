import asyncio
import os
from typing import AsyncIterator, List, Optional

from jet.logger import logger
from jet.utils.inspect_utils import get_entry_file_dir
from playwright.async_api import Page as AsyncPage
from tqdm import tqdm

from jet.scrapers.browser.playwright_helpers.browser_sessions import (
    asetup_browser_page,
    setup_async_browser_session,
    setup_browser_page,
)
from jet.scrapers.browser.playwright_helpers.types import (
    PageContent,
    PageDimensions,
    REDIS_CONFIG,
)
from jet.cache.redis.utils import RedisCache


def fetch_page_content_sync(
    url: str,
    wait_for_css: Optional[List[str]],
    max_wait_timeout: int = 10000,
    headless: bool = True,
    use_cache: bool = False,
) -> PageContent:
    """Fetches page content synchronously, including screenshot and HTML."""
    cache = RedisCache(config=REDIS_CONFIG)
    cache_key = url
    cached_result = cache.get(cache_key) if use_cache else None
    browser_page = setup_browser_page(headless=headless)
    if cached_result:
        logger.log(
            "scrape_url: Cache hit for", cache_key, colors=["LOG", "BRIGHT_SUCCESS"]
        )
        return cached_result
    if wait_for_css:
        logger.log("Waiting for elements css:", wait_for_css, colors=["GRAY", "DEBUG"])
        for css_selector in wait_for_css:
            browser_page.wait_for_selector(css_selector, timeout=max_wait_timeout)
    generated_dir = os.path.join(get_entry_file_dir(), "generated")
    screenshot_path = f"{generated_dir}/example.png"
    browser_page.screenshot(path=screenshot_path)
    dimensions: PageDimensions = browser_page.evaluate("""() => ({
        width: document.documentElement.clientWidth,
        height: document.documentElement.clientHeight,
        deviceScaleFactor: window.devicePixelRatio
    })""")
    result: PageContent = {
        "url": url,
        "dimensions": dimensions,
        "screenshot": os.path.realpath(screenshot_path),
        "html": browser_page.content(),
    }
    if use_cache:
        cache.set(cache_key, result)
    return result


async def fetch_page_content_async(
    url: str,
    wait_for_css: Optional[List[str]],
    page: Optional[AsyncPage] = None,
    max_wait_timeout: int = 10000,
    headless: bool = True,
    use_cache: bool = False,
) -> PageContent:
    """Fetches page content asynchronously, including screenshot and HTML."""
    cache = RedisCache(config=REDIS_CONFIG)
    cache_key = url
    cached_result = cache.get(cache_key) if use_cache else None
    browser_page = page or await asetup_browser_page(headless=headless)
    try:
        if cached_result:
            logger.log(
                "scrape_url: Cache hit for", cache_key, colors=["LOG", "BRIGHT_SUCCESS"]
            )
            return cached_result
        if wait_for_css:
            logger.log(
                "Waiting for elements css:", wait_for_css, colors=["GRAY", "DEBUG"]
            )
            for css_selector in wait_for_css:
                await browser_page.wait_for_selector(
                    css_selector, timeout=max_wait_timeout
                )
        generated_dir = os.path.join(get_entry_file_dir(), "generated")
        screenshot_path = f"{generated_dir}/example.png"
        await browser_page.screenshot(path=screenshot_path)
        dimensions: PageDimensions = await browser_page.evaluate("""() => ({
            width: document.documentElement.clientWidth,
            height: document.documentElement.clientHeight,
            deviceScaleFactor: window.devicePixelRatio
        })""")
        result: PageContent = {
            "url": url,
            "dimensions": dimensions,
            "screenshot": os.path.realpath(screenshot_path),
            "html": await browser_page.content(),
        }
        if use_cache:
            cache.set(cache_key, result)
        return result
    finally:
        if not page:
            await browser_page.close()


def scrape_sync(
    url: str,
    wait_for_css: Optional[List[str]] = None,
    headless: bool = True,
    use_cache: bool = False,
) -> PageContent:
    """Scrapes a webpage synchronously."""
    browser_page = setup_browser_page(headless=headless)
    browser_page.goto(url, wait_until="domcontentloaded")
    return fetch_page_content_sync(url, wait_for_css, use_cache=use_cache)


async def scrape_async(
    url: str,
    wait_for_css: Optional[List[str]] = None,
    headless: bool = True,
    use_cache: bool = False,
) -> PageContent:
    """Scrapes a webpage asynchronously."""
    browser_page = await asetup_browser_page(headless=headless)
    try:
        await browser_page.goto(url)
        return await fetch_page_content_async(
            url, wait_for_css, page=browser_page, use_cache=use_cache
        )
    finally:
        await browser_page.close()


async def scrape_async_limited(
    urls: List[str], max_concurrent_tasks: int = 2, headless: bool = False
) -> List[PageContent]:
    """Scrapes multiple URLs asynchronously, limiting concurrent tasks while sharing browser pages."""
    pages = await setup_async_browser_pool(max_concurrent_tasks, headless)
    page_queue = asyncio.Queue()
    for page in pages:
        await page_queue.put(page)
    results = []
    progress_bar = tqdm(total=len(urls), desc="Scraping Progress", unit="url")

    async def bound_scrape(url) -> PageContent:
        """Scrape a single URL using an available browser page from the queue."""
        page = await page_queue.get()
        try:
            result = await scrape_async(url)
            results.append(result)
            progress_bar.update(1)
        finally:
            await page_queue.put(page)
        return result

    semaphore = asyncio.Semaphore(max_concurrent_tasks)

    async def controlled_scrape(url):
        async with semaphore:
            return await bound_scrape(url)

    await asyncio.gather(*(controlled_scrape(url) for url in urls))
    for page in pages:
        await page.close()
    progress_bar.close()
    return results
