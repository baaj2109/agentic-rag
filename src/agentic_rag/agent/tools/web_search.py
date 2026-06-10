from __future__ import annotations

import httpx
from bs4 import BeautifulSoup


async def web_search(query: str) -> str:
    url = f"https://html.duckduckgo.com/html/?q={query}"
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for item in soup.select(".result__body")[:5]:
            snippet = item.get_text(strip=True)
            if snippet:
                results.append(snippet[:300])
        return "\n\n".join(results) if results else "No web search results found."
