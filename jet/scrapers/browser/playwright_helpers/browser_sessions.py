import os
import shutil

from fake_useragent import UserAgent
from jet.logger import logger
from jet.scrapers.browser.config import PLAYWRIGHT_CHROMIUM_EXECUTABLE
from jet.scrapers.browser.playwright_helpers.config import CHROMIUM_GPU_ARGS
from jet.utils.inspect_utils import get_entry_file_dir
from playwright.async_api import Browser as AsyncBrowser
from playwright.async_api import Page as AsyncPage
from playwright.async_api import async_playwright
from playwright.sync_api import Browser as SyncBrowser
from playwright.sync_api import Page as SyncPage
from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

browser_page = None


def setup_browser_page(page: SyncPage | None = None, headless: bool = True):
    global browser_page
    if not browser_page:
        browser_page = page or setup_sync_browser_page(headless=headless)
    return browser_page


async def asetup_browser_page(*, headless: bool = True) -> AsyncPage:
    """Sets up an asynchronous Playwright browser page with anti-detection settings."""
    browser = await setup_async_browser_session(headless=headless)
    return await browser.new_page()


def setup_sync_browser_session(*, headless: bool = True) -> SyncBrowser:
    """Sets up a synchronous Playwright browser session with v2.x stealth applied to persistent context."""
    logger.log("Initializing sync Playwright with stealth...", colors=["BLUE", "INFO"])
    playwright = sync_playwright().start()
    ua = UserAgent()
    generated_dir = os.path.join(get_entry_file_dir(), "generated")
    user_data_dir = os.path.join(generated_dir, "browser_context")
    shutil.rmtree(user_data_dir, ignore_errors=True)
    logger.log(
        f"Launching persistent context at: {user_data_dir}", colors=["GRAY", "DEBUG"]
    )
    context = playwright.chromium.launch_persistent_context(
        user_data_dir=user_data_dir,
        headless=headless,
        executable_path=PLAYWRIGHT_CHROMIUM_EXECUTABLE,
        user_agent=ua.random,
        viewport={"width": 1440, "height": 900, "deviceScaleFactor": 0.9},
        args=CHROMIUM_GPU_ARGS,
    )
    stealth = Stealth()
    try:
        stealth.apply_stealth_sync(context)
        logger.log(
            "Stealth evasions applied successfully to persistent context",
            colors=["GREEN", "SUCCESS"],
        )
    except Exception as e:
        logger.log(
            f"Failed to apply stealth to persistent context: {e}",
            colors=["RED", "ERROR"],
        )
    return context


async def setup_async_browser_session(*, headless: bool = True) -> AsyncBrowser:
    """Sets up an asynchronous Playwright browser session with v2.x stealth applied to persistent context."""
    logger.log("Initializing async Playwright with stealth...", colors=["BLUE", "INFO"])
    playwright = await async_playwright().start()
    ua = UserAgent()
    generated_dir = os.path.join(get_entry_file_dir(), "generated")
    user_data_dir = os.path.join(generated_dir, "browser_context")
    shutil.rmtree(user_data_dir, ignore_errors=True)
    logger.log(
        f"Launching persistent context at: {user_data_dir}", colors=["GRAY", "DEBUG"]
    )
    context = await playwright.chromium.launch_persistent_context(
        user_data_dir=user_data_dir,
        headless=headless,
        executable_path=PLAYWRIGHT_CHROMIUM_EXECUTABLE,
        user_agent=ua.random,
        viewport={"width": 1440, "height": 900, "deviceScaleFactor": 0.9},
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
    return context


def setup_sync_browser_page(*, headless: bool = False) -> SyncPage:
    """Sets up a synchronous Playwright browser session and returns the browser instance."""
    browser = setup_sync_browser_session(headless=headless)
    return browser.new_page()


async def setup_async_browser_page(*, headless: bool = False) -> AsyncPage:
    """Sets up an asynchronous Playwright browser page and returns the browser instance."""
    browser = await setup_async_browser_session(headless=headless)
    return await browser.new_page()


async def setup_browser_pool(
    max_pages: int = 2, headless: bool = False
) -> list[AsyncPage]:
    """Creates a pool of browser pages to be shared among tasks."""
    browser = await setup_async_browser_session(headless=headless)
    return [await browser.new_page() for _ in range(max_pages)]
