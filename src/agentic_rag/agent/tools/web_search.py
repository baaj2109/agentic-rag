from __future__ import annotations

import httpx
from bs4 import BeautifulSoup


async def web_search(query: str) -> str:
    """Search the web via DuckDuckGo HTML search.

    Returns up to 5 result snippets, each truncated to 300 characters.
    Used by the agent when local files and the knowledge base are
    insufficient.

    Args:
        query: Web search query string.

    Returns:
        Newline-separated result snippets, or an empty-result message.
    """
    url = f"https://html.duckduckgo.com/html/?q={query}"  # DuckDuckGo 的 HTML 版搜尋（不需要 API key）
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for item in soup.select(".result__body")[:5]:
            snippet = item.get_text(strip=True)
            if snippet:
                results.append(snippet[:300])
        return "\n\n".join(results) if results else "No web search results found."
