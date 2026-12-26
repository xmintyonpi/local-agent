"""Research mode — LLM-driven query → crawl → synthesize loop.

The agent takes a query, uses the LLM to generate sub-questions, crawls those,
and synthesizes findings. This is the "they make you money" mode.
"""

import asyncio
import json
import time
from typing import List, Dict

from .browser import Browser
from .crawl import crawl, CrawlConfig


async def research_loop(query: str, depth: int = 3, tor: bool = False):
    """Research loop: query → LLM sub-questions → crawl → synthesize.

    Yields intermediate results and final synthesis.
    """
    print(f"[research] Starting research on: {query}")
    crawl_config = CrawlConfig(max_depth=depth, tor=tor, max_pages=50)

    async def llm_generate(prompt: str) -> str:
        """Call the local LLM via OpenAI-compatible endpoint."""
        import httpx
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
            payload = {
                "model": "gpt-4",
                "messages": [
                    {"role": "system", "content": "You are a research assistant. Generate 3 concise follow-up questions to explore the topic further."},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 150,
            }
            resp = await client.post("/v1/chat/completions", json=payload)
            data = resp.json()
            return data.get("choices", [{}])[0].get("message", {}).get("content", "")

    # Phase 1: Initial crawl on the query
    print("[research] Phase 1: Initial crawl")
    pages = await crawl(query, config=crawl_config)
    yield {
        "phase": "initial_crawl",
        "pages": len(pages),
        "query": query,
    }

    # Phase 2: Generate sub-questions and crawl iteratively
    synthesized = ""
    sub_queries = []
    async with Browser() as browser:
        # First LLM call to get sub-questions
        prompt = f"Based on these pages: {[p['title'] for p in pages[:3]]}\n\nWhat are 3 specific research questions we should explore next?"
        sub_q_text = await llm_generate(prompt)
        print(f"[research] LLM generated sub-questions: {sub_q_text}")
        # Parse sub-questions (simple split on numbers)
        sub_queries = [q.strip() for q in sub_q_text.split('\n') if q.strip() and not q.isdigit()]

    for i, sub_q in enumerate(sub_queries[:2]):  # Limit to 2 for demo
        print(f"[research] Phase 3.{i+1}: Crawling sub-question: {sub_q}")
        sub_pages = await crawl(sub_q, config=crawl_config)
        pages.extend(sub_pages)
        yield {
            "phase": "sub_crawl",
            "sub_question": sub_q,
            "pages_added": len(sub_pages),
        }
        # Small delay to avoid overwhelming
        await asyncio.sleep(2)

    # Phase 3: Synthesize findings
    print("[research] Phase 4: Synthesizing findings")
    # Simple synthesis - could be replaced with a proper LLM call
    synthesis_prompt = f"Synthesize findings from these pages (titles): {[p['title'] for p in pages[:10]]}\n\nProvide a concise research summary and key insights."
    synthesis = await llm_generate(synthesis_prompt)
    yield {
        "phase": "synthesis",
        "summary": synthesis,
        "total_pages": len(pages),
    }

    print(f"[research] Complete. Found {len(pages)} pages, synthesis generated.")
