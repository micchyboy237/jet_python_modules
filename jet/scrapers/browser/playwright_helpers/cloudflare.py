import asyncio
import time
from typing import Optional, Union

from jet.logger import logger
from playwright.async_api import Frame
from playwright.async_api import Page as AsyncPage

from jet.scrapers.browser.playwright_helpers.config import (
    CF_INTERSTITIAL_URLS,
    CF_TURNSTILE_SELECTORS,
)


async def _cf_is_interstitial(page: AsyncPage) -> bool:
    """Check if page is a Cloudflare interstitial challenge."""
    try:
        current_url = page.url
        if any(url in current_url for url in CF_INTERSTITIAL_URLS):
            return True
        cf_params = await page.evaluate("window.cfParams")
        if cf_params:
            return True
        return False
    except Exception:
        return False


async def _cf_has_turnstile_widget(queryable: Union[AsyncPage, Frame]) -> bool:
    """Check if page contains a Cloudflare Turnstile widget."""
    try:
        for selector in CF_TURNSTILE_SELECTORS:
            elements = queryable.locator(selector)
            if await elements.count() > 0:
                return True
        return False
    except Exception:
        return False


async def _cf_detect_challenge_type(page: AsyncPage) -> Optional[str]:
    """Detect the type of Cloudflare challenge present."""
    if await _cf_is_interstitial(page):
        return "interstitial"
    for frame in page.frames:
        if await _cf_has_turnstile_widget(frame):
            return "turnstile"
    return None


async def _cf_solve_interstitial(page: AsyncPage, timeout: int = 30) -> bool:
    """Solve Cloudflare interstitial challenge by waiting for auto-resolution."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        if not await _cf_is_interstitial(page):
            return True
        try:
            verify_button = page.locator(
                'button:has-text("Verify"), input[type="submit"]'
            )
            if await verify_button.count() > 0:
                await verify_button.first.click()
                await asyncio.sleep(2)
        except Exception:
            pass
        await asyncio.sleep(1)
    return False


async def _cf_solve_turnstile(page: AsyncPage, timeout: int = 10) -> bool:
    """Solve Cloudflare Turnstile challenge by clicking the checkbox."""
    cf_iframe = None
    for frame in page.frames:
        if "challenges.cloudflare.com" in frame.url:
            cf_iframe = frame
            break
    if not cf_iframe:
        return False
    try:
        checkbox = cf_iframe.locator('input[type="checkbox"], .cf-turnstile input')
        await checkbox.wait_for(state="visible", timeout=timeout * 1000)
        await checkbox.first.click()
        logger.debug("Clicked Turnstile checkbox")
        await asyncio.sleep(3)
        success_elements = cf_iframe.locator('#success, [aria-label*="success"]')
        if await success_elements.count() > 0:
            return True
        await asyncio.sleep(2)
        return not await _cf_has_turnstile_widget(page)
    except Exception:
        return False


async def auto_solve_cloudflare(page: AsyncPage, timeout: int = 30) -> bool:
    """
    Automatically detect and solve Cloudflare challenges on the current page.
    ...
    """
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=10000)
    except Exception:
        pass
    challenge_type = await _cf_detect_challenge_type(page)
    if not challenge_type:
        return True
    logger.info(
        f"Detected Cloudflare {challenge_type} challenge. Attempting to solve..."
    )
    if challenge_type == "interstitial":
        success = await _cf_solve_interstitial(page, timeout=timeout)
    elif challenge_type == "turnstile":
        success = await _cf_solve_turnstile(page, timeout=timeout)
    else:
        return False
    if success:
        logger.info("Cloudflare challenge solved successfully.")
        try:
            await page.wait_for_load_state("networkidle", timeout=10000)
        except Exception:
            pass
        return True
    else:
        logger.warning("Failed to solve Cloudflare challenge.")
        return False
