from __future__ import annotations

import httpx
from bs4 import BeautifulSoup
from agentic_rag.utils import retry


@retry(attempts=3, delay=2.0)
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
    try:
        async with httpx.AsyncClient(timeout=15) as client:  # 建立 HTTP 客戶端
            resp = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                },
            )  # 發送搜尋請求

            if resp.status_code == 403:  # 被封鎖時回傳錯誤
                return "Error: Web search service (DuckDuckGo) blocked the request. Please try again later or use local tools."

            resp.raise_for_status()  # 檢查 HTTP 狀態
            soup = BeautifulSoup(resp.text, "html.parser")  # 解析 HTML
            results = []

            # 檢查結果區塊是否存在
            items = soup.select(".result__body")  # 選取結果區塊
            if not items:
                # 檢查是否被轉導到機器人驗證
                if "ddg" in resp.text.lower() and ("robot" in resp.text.lower() or "captcha" in resp.text.lower()):
                    return "Error: Web search triggered a CAPTCHA/bot detection. Please try a different query or local tools."
                return (
                    "No web search results found. (The page structure might have changed or query returned no matches)"
                )

            for item in items[:5]:  # 取前 5 筆結果
                snippet = item.get_text(strip=True)  # 提取純文字摘要
                if snippet:
                    results.append(snippet[:300])  # 截斷至 300 字元
            return "\n\n".join(results) if results else "No snippets extracted from search results."  # 合併結果
    except Exception as e:  # 捕捉例外並回傳錯誤訊息
        return f"Web search error: {e}"
