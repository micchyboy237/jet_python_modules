CHROMIUM_GPU_ARGS = [
    "--use-gl=egl",
    "--enable-gpu-rasterization",
    "--enable-zero-copy",
    "--disable-software-rasterizer",
    "--ignore-gpu-blocklist",
]

CF_INTERSTITIAL_URLS = [
    "challenges.cloudflare.com",
    "/cdn-cgi/challenge-platform/",
]

CF_TURNSTILE_SELECTORS = [
    "[data-sitekey]",
    ".cf-turnstile",
    '[class*="turnstile"]',
    'iframe[src*="challenges.cloudflare.com"]',
]
