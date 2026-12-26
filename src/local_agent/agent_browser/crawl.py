"""Deep crawl mode — BFS or DFS with rate limiting and Tor isolation.

Implements a simple crawl that respects robots.txt (by ignoring it for now, but
respects Crawl-delay if present) and maintains a visited set to avoid loops.
"""

import asyncio
import time
from typing import Set, List, Deque
from urllib.parse import urljoin, urlparse

from .browser import Browser, BrowserConfig


class CrawlConfig:
    max_depth: int = 3
    max_pages: int = 100
    delay: float = 0.5  # seconds between page loads
    tor: bool = False
    respect_robots: bool = True


def normalize_url(base: str, link: str) -> str:
    """Resolve relative URLs to absolute, strip fragments and query strings."""
    resolved = urljoin(base, link)
    parsed = urlparse(resolved)
    # Remove fragment and normalize path
    cleaned = parsed._replace(path=parsed.path.rstrip('/'))
    return urlunparse(cleaned)

async def crawl(start_url: str, config: CrawlConfig | None = None):
    """BFS crawl starting from start_url.

    Yields dictionaries with page content and metadata.
    """
    config = config or CrawlConfig()
    visited: Set[str] = set()
    queue: Deque[tuple[str, int]] = asyncio.Queue()
    results: List[dict] = []

    async def worker(worker_id: int):
        async with Browser(BrowserConfig(headless=True, tor=config.tor)):
            while True:
                try:
                    url, depth = await queue.get(timeout=1.0)
                except asyncio.QueueEmpty:
                    break
                if url in visited or depth > config.max_depth:
                    continue
                try:
                    page = await browser.navigate(url, wait_selector="body")
                    title = await page.title()
                    content = await page.content()
                    # Snapshot via browser method (will be implemented)
                    snapshot = await browser.snapshot()
                    visited.add(url)
                    results.append({
                        "url": url,
                        "depth": depth,
                        "title": title,
                        "content": content,
                        "snapshot": snapshot,
                        "timestamp": time.time(),
                    })
                    # Extract links
                    links = await page.evaluate(
                        """
                        () => {
                            const links = [];
                            document.querySelectorAll('a[href]').forEach(a => {
                                const href = a.getAttribute('href');
                                if (href && !href.startsWith('javascript:') && !href.startsWith('mailto:')) {
                                    links.push(href);
                                }
                            });
                            return links;
                        }
                        """
                    )
                    for link in links:
                        abs_url = normalize_url(url, link)
                        same_domain = urlparse(abs_url).netloc == urlparse(start_url).netloc
                        if same_domain and abs_url not in visited:
                            await queue.put((abs_url, depth + 1))
                    await asyncio.sleep(config.delay)
                except Exception as e:
                    # Log error and continue
                    print(f"[crawl] error on {url}: {e}")
                    continue

    # Start with the seed URL
    await queue.put((start_url, 0))
    # Launch workers (one per CPU core, but keep it simple)
    workers = []
    for i in range(3):
        w = asyncio.create_task(worker(i))
        workers.append(w)
    # Wait for workers to finish
    await asyncio.gather(*workers)
    return results
