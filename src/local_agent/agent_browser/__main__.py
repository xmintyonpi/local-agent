"""agent_browser CLI.

Usage:
    python -m local_agent.agent_browser serve
    python -m local_agent.agent_browser crawl [URL] [--depth N] [--tor]
    python -m local_agent.agent_browser research [QUERY] [--depth N] [--tor]
    python -m local_agent.agent_browser one-shot [URL] [--tor]

All modes expose an OpenAI-compatible /v1/chat/completions endpoint via a Unix
socket (daemon mode). The LLM interface is a single function that can be swapped
by changing one URL in this file.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Optional
import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .browser import Browser, BrowserConfig
from .daemon import DaemonServer
from .crawl import crawl, CrawlConfig
from .research import research_loop

# -------------------------------------------------------------------
# LLM CONFIG — change ONE line to switch between local Ollama and Lium box
# -------------------------------------------------------------------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

app = FastAPI(title="agent_browser daemon")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------------------------
# OpenAI-compatible endpoint
# -------------------------------------------------------------------
@app.get("/v1/models")
async def list_models():
    async with httpx.AsyncClient(base_url=LLM_BASE_URL) as client:
        if LLM_API_KEY:
            client.headers["Authorization"] = f"Bearer {LLM_API_KEY}"
        resp = await client.get("/v1/models")
        return resp.json()

@app.post("/v1/chat/completions")
async def chat_completions(request: dict):
    async with httpx.AsyncClient(base_url=LLM_BASE_URL) as client:
        if LLM_API_KEY:
            client.headers["Authorization"] = f"Bearer {LLM_API_KEY}"
        payload = {
            "model": request.get("model", "gpt-4"),
            "messages": request.get("messages", []),
            "max_tokens": request.get("max_tokens", None),
            "temperature": request.get("temperature", 0.7),
            "stream": request.get("stream", False),
        }
        resp = await client.post("/v1/chat/completions", json=payload)
        return resp.json()

# -------------------------------------------------------------------
# Daemon mode
# -------------------------------------------------------------------
_daemon: Optional[DaemonServer] = None

def run_daemon(socket_path: Path):
    global _daemon
    if _daemon is None:
        _daemon = DaemonServer(socket_path)
    def stop():
        if _daemon:
            _daemon.stop()
    app.add_event_handler("shutdown", stop)
    uvicorn.run(
        app,
        uds=str(socket_path),
        uds_permission_mode="755",
    )

# -------------------------------------------------------------------
# CLI commands
# -------------------------------------------------------------------
parser = argparse.ArgumentParser(description="agent_browser: browser + crawl + research daemon")
parser.add_argument("--tor", action="store_true", help="Run Playwright with Tor proxy (requires tor service)")
parser.add_argument("--headless", action="store_true", default=True, help="Run browser headless")
parser.add_argument("--socket-path", type=str, default=str(Path.home() / ".agent_browser.sock"), help="Unix socket path for daemon")

subparsers = parser.add_subparsers(dest="command", required=True)

# serve
serve_parser = subparsers.add_parser("serve", help="Start daemon server")
serve_parser.add_argument("--socket-path", type=str, default=str(Path.home() / ".agent_browser.sock"), help="Unix socket path for daemon")
serve_parser.set_defaults(func=lambda args: run_daemon(Path(args.socket_path)))

# crawl
crawl_parser = subparsers.add_parser("crawl", help="Deep crawl starting from URL")
crawl_parser.add_argument("url", help="Start URL")
crawl_parser.add_argument("--depth", type=int, default=2, help="Crawling depth")
crawl_parser.add_argument("--tor", action="store_true", help="Use Tor for crawling")
def crawl_sub(args):
    config = CrawlConfig(max_depth=args.depth, tor=args.tor)
    return asyncio.run(crawl(args.url, config=config))

crawl_parser.set_defaults(func=crawl_sub)

# research
research_parser = subparsers.add_parser("research", help="LLM research loop")
research_parser.add_argument("query", help="Research query")
research_parser.add_argument("--depth", type=int, default=3, help="Research depth")
research_parser.add_argument("--tor", action="store_true", help="Use Tor for research")
def research_sub(args):
    async def wrapped():
        async for result in research_loop(args.query, depth=args.depth, tor=args.tor):
            print(json.dumps(result, indent=2))
    return asyncio.run(wrapped())

research_parser.set_defaults(func=research_sub)

# one-shot
oneshot_parser = subparsers.add_parser("one-shot", help="One-shot page snapshot and analysis")
oneshot_parser.add_argument("url", help="Target URL")
oneshot_parser.add_argument("--tor", action="store_true", help="Use Tor for request")
def oneshot_sub(args):
    async def wrapped():
        browser = Browser(BrowserConfig(headless=args.headless, tor=args.tor))
        async with browser:
            page = await browser.reset_page()
            snapshot = await browser.snapshot()
            print(json.dumps(snapshot, indent=2))
    return asyncio.run(wrapped())

oneshot_parser.set_defaults(func=oneshot_sub)

# Global config
def global_config(args):
    BrowserConfig.headless = args.headless
    BrowserConfig.tor = args.tor
    return BrowserConfig

def main():
    args = parser.parse_args()
    global_config(args)
    if args.command == "serve":
        run_daemon(Path(args.socket_path))
    else:
        asyncio.run(args.func(args))

if __name__ == "__main__":
    main()
