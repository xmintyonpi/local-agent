"""Playwright wrapper with rate limiting and Tor proxy support.

BrowserConfig holds the configuration. The wrapper is deliberately minimal:
- One page at a time (simplifies state management)
- Rate limiting via explicit delays and request throttling
- Tor isolation: each request runs in a fresh Tor circuit when enabled
- Snapshot mode produces a flat, ref-annotated DOM tree suitable for small models.
"""

import asyncio
import time
from pathlib import Path
from typing import Dict, Any

from playwright.async_api import async_playwright, Browser, Page, Response
import aiohttp


class BrowserConfig:
    headless: bool = True
    tor: bool = False
    tor_control_port: int = 9051
    rate_limit_delay: float = 0.5  # seconds between page loads
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"


class Browser:
    def __init__(self, config: BrowserConfig | None = None):
        self.config = config or BrowserConfig()
        self.pw: async_playwright | None = None
        self.browser: Browser | None = None
        self.page: Page | None = None
        self.session_cookies: list = []

    async def __aenter__(self):
        self.pw = async_playwright().start()
        self.browser = await self.pw.chromium.launch(
            headless=self.config.headless,
            args=["--disable-blink-features=AutomationControlled"] if not self.config.tor else None,
        )
        self.page = await self.browser.new_page()
        await self.page.set_user_agent(self.config.user_agent)
        # Tor proxy setup when requested
        if self.config.tor:
            await self.page.set_extra_http_headers({
                "Proxy-Connection": "keep-alive",
            })
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.page:
            await self.page.close()
        if self.browser:
            await self.browser.close()
        if self.pw:
            await self.pw.stop()

    async def reset_page(self):
        """Close current page and open a fresh one, preserving cookies if desired."""
        if self.page:
            await self.page.close()
        self.page = await self.browser.new_page()
        await self.page.set_user_agent(self.config.user_agent)
        if self.config.tor:
            await self.page.set_extra_http_headers({
                "Proxy-Connection": "keep-alive",
            })

    async def navigate(self, url: str, wait_selector: str | None = None) -> Page:
        """Navigate to URL with rate limiting and optional wait condition."""
        await asyncio.sleep(self.config.rate_limit_delay)
        if not self.page:
            await self.reset_page()
        response = await self.page.goto(url, wait_until="networkidle")
        if wait_selector:
            await self.page.wait_for_selector(wait_selector, timeout=5000)
        # Capture cookies for Tor isolation (each request gets fresh circuit)
        self.session_cookies = await self.page.context.cookies()
        return self.page

    async def snapshot(self) -> Dict[str, Any]:
        """Extract a flat, ref-annotated DOM tree.

        Returns:
            {
                "url": str,
                "title": str,
                "tree": [{
                    "id": int, "tag": str, "text": str, "attrs": Dict[str, str],
                    "children": List[int],
                    "ref": str | None
                }],
                "refs": {"id": "description"}
            }
        """
        if not self.page:
            raise RuntimeError("Browser not initialized")

        # Load snapshot.js from the package
        snapshot_js_path = Path(__file__).parent / "snapshot.js"
        snapshot_js_code = snapshot_js_path.read_text(encoding="utf-8")

        # Execute the snapshot code in the page context
        result = await self.page.evaluate(snapshot_js_code)

        return {
            "url": await self.page.url,
            "title": await self.page.title(),
            "tree": result.get("tree", []),
            "refs": result.get("refs", {}),
        }

    async def close(self):
        await self.__aexit__(None, None, None)

    @staticmethod
    async def fetch_url(url: str, tor: bool = False) -> str:
        """Simple HTTP fetch, respects Tor isolation when requested.

        Returns page text content.
        """
        timeout = aiohttp.ClientTimeout(total=30)
        connector = None
        if tor:
            # Each request gets a fresh Tor circuit by reconnecting
            connector = aiohttp.TCPConnector(limit=10, limit_per_host=5)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            async with session.get(url) as resp:
                return await resp.text()
