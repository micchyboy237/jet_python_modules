import asyncio

from jet.logger import logger

from jet.scrapers.browser.playwright_helpers.types import ScrollMode, ScrollStrategy


async def scroll_to_bottom(
    page,
    *,
    strategy: ScrollStrategy = "until_stable",
    mode: ScrollMode = "increment",
    max_attempts: int = 15,
    delay_ms: int = 1400,
    overall_timeout_ms: int = 45000,
) -> None:
    """Scroll to bottom of page with various strategies."""
    if strategy == "none":
        return
    logger.debug(f"Starting scroll_to_bottom ({strategy}, mode={mode})")
    start_time = asyncio.get_event_loop().time()
    last_height = await page.evaluate("document.documentElement.scrollHeight")
    STABILIZE_THRESHOLD_PX = 150
    no_change_count = 0
    MAX_NO_CHANGE = 4
    for attempt in range(1, max_attempts + 1):
        if (
            overall_timeout_ms
            and (asyncio.get_event_loop().time() - start_time) * 1000
            > overall_timeout_ms
        ):
            logger.warning("Scroll timeout reached")
            break
        if mode == "jump":
            await page.evaluate(
                "window.scrollTo(0, document.documentElement.scrollHeight)"
            )
        else:
            await page.evaluate("window.scrollBy(0, window.innerHeight * 0.9)")
        await page.wait_for_timeout(delay_ms)
        if strategy == "once":
            break
        metrics = await page.evaluate("""() => ({
            scrollHeight: document.documentElement.scrollHeight,
            scrollY: window.scrollY,
            innerHeight: window.innerHeight
        })""")
        new_height = metrics["scrollHeight"]
        view_bottom = metrics["scrollY"] + metrics["innerHeight"]
        bottom_reached = view_bottom >= (new_height - STABILIZE_THRESHOLD_PX)
        height_changed = new_height != last_height
        logger.debug(
            f"Attempt {attempt}/{max_attempts} | "
            f"scrollY={metrics['scrollY']}, viewBottom={view_bottom}, "
            f"scrollHeight={new_height}, bottom_reached={bottom_reached}, "
            f"height_changed={height_changed}"
        )
        if not height_changed:
            no_change_count += 1
        else:
            no_change_count = 0
        if mode == "increment":
            if bottom_reached:
                if height_changed:
                    logger.debug("Near bottom but height still changing    continue")
                else:
                    logger.debug(
                        f"Reached near bottom and height stable after {attempt} attempts"
                    )
                    break
            elif no_change_count >= MAX_NO_CHANGE:
                logger.warning(
                    f"Height not changing for {no_change_count} attempts, but not at bottom yet    stopping to avoid infinite loop"
                )
                break
        else:
            if not height_changed:
                logger.debug(
                    f"Scroll stabilized (height only) after {attempt} attempts"
                )
                break
        last_height = new_height
    else:
        logger.info(
            f"Reached max scroll attempts ({max_attempts}) without stabilization"
        )
