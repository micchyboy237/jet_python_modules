from typing import Literal, Optional, TypedDict

from jet.cache.redis.types import RedisConfigParams
from jet.cache.redis.utils import RedisCache

REDIS_CONFIG = RedisConfigParams(port=6379)

cache = RedisCache(config=REDIS_CONFIG)

ScrollStrategy = Literal["none", "once", "until_stable"]
ScrollMode = Literal["jump", "increment"]
ScrapeStatus = Literal["started", "completed", "failed_no_html", "failed_error"]


class PageDimensions(TypedDict):
    width: int
    height: int
    deviceScaleFactor: float


class PageContent(TypedDict):
    url: str
    dimensions: PageDimensions
    screenshot: str
    html: str


class ScrapeResult(TypedDict):
    url: str
    status: ScrapeStatus
    html: Optional[str]
    screenshot: Optional[bytes]
