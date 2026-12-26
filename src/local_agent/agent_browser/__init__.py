"""agent_browser: browser automation module for local research and crawling.

Provides three modes:
- serve: OpenAI-compatible daemon server over Unix socket
- crawl: Deep crawl starting from a URL
- research: LLM-driven research loop

All modes support Tor isolation for privacy.
"""

from .browser import Browser, BrowserConfig
from .daemon import DaemonServer
from .crawl import crawl, CrawlConfig, normalize_url
from .research import research_loop

__version__ = "0.1.0"

__all__ = [
    "Browser",
    "BrowserConfig",
    "DaemonServer",
    "crawl",
    "CrawlConfig",
    "normalize_url",
    "research_loop",
]
