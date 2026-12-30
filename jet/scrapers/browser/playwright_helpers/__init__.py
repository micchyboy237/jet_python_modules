"""
Playwright helper package.

Re-exports the full public API of the former single-module
``playwright_helpers.py`` so existing imports keep working, e.g.:

    from jet.scrapers.browser.playwright_helpers import ascrape_urls
    from jet.scrapers.browser.playwright_helpers import ScrapeResult
"""

from jet.scrapers.browser.playwright_helpers.types import (
    REDIS_CONFIG,
    PageContent,
    PageDimensions,
    ScrapeResult,
    ScrollMode,
    ScrollStrategy,
    ScrapeStatus,
    cache,
)
from jet.scrapers.browser.playwright_helpers.config import (
    CF_INTERSTITIAL_URLS,
    CF_TURNSTILE_SELECTORS,
    CHROMIUM_GPU_ARGS,
)
from jet.scrapers.browser.playwright_helpers.browser_sessions import (
    asetup_browser_page,
    browser_page,
    setup_async_browser_page,
    setup_async_browser_session,
    setup_browser_page,
    setup_browser_pool,
    setup_sync_browser_page,
    setup_sync_browser_session,
)
from jet.scrapers.browser.playwright_helpers.content_fetchers import (
    fetch_page_content_async,
    fetch_page_content_sync,
    scrape_async,
    scrape_async_limited,
    scrape_sync,
)
from jet.scrapers.browser.playwright_helpers.scrolling import scroll_to_bottom
from jet.scrapers.browser.playwright_helpers.cloudflare import (
    auto_solve_cloudflare,
    _cf_detect_challenge_type,
    _cf_has_turnstile_widget,
    _cf_is_interstitial,
    _cf_solve_interstitial,
    _cf_solve_turnstile,
)
from jet.scrapers.browser.playwright_helpers.batch_scrapers import (
    _scrape_single_url,
    ascrape_urls,
    scrape_urls,
)

__all__ = [
    # types
    "REDIS_CONFIG",
    "PageContent",
    "PageDimensions",
    "ScrapeResult",
    "ScrollMode",
    "ScrollStrategy",
    "ScrapeStatus",
    "cache",
    # config
    "CF_INTERSTITIAL_URLS",
    "CF_TURNSTILE_SELECTORS",
    "CHROMIUM_GPU_ARGS",
    # browser sessions
    "asetup_browser_page",
    "browser_page",
    "setup_async_browser_page",
    "setup_async_browser_session",
    "setup_browser_page",
    "setup_browser_pool",
    "setup_sync_browser_page",
    "setup_sync_browser_session",
    # content fetchers
    "fetch_page_content_async",
    "fetch_page_content_sync",
    "scrape_async",
    "scrape_async_limited",
    "scrape_sync",
    # scrolling
    "scroll_to_bottom",
    # cloudflare
    "auto_solve_cloudflare",
    "_cf_detect_challenge_type",
    "_cf_has_turnstile_widget",
    "_cf_is_interstitial",
    "_cf_solve_interstitial",
    "_cf_solve_turnstile",
    # batch scrapers
    "_scrape_single_url",
    "ascrape_urls",
    "scrape_urls",
]
