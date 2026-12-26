# agent_browser module

A browser automation module for local research and crawling tasks. Provides three modes:

1. **serve** - OpenAI-compatible daemon server over Unix socket
2. **crawl** - Deep crawl starting from a URL
3. **research** - LLM-driven research loop with sub-questions

## Usage

```bash
# Start the daemon server
agent_browser_serve

# Deep crawl a site
agent_browser_crawl https://example.com --depth 2

# Run research loop
agent_browser_research "AI safety" --depth 3

# One-shot snapshot
agent_browser_one_shot https://example.com
```

## LLM Configuration

Edit `src/local_agent/agent_browser/__main__.py` to change between local Ollama and Lium box:

```python
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434")
# or:
# LLM_BASE_URL = "https://api.lium.ai/v1"
```

## Dependencies

- playwright
- httpx
- uvicorn
- fastapi
- aiohttp
