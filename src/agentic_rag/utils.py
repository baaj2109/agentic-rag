from __future__ import annotations

import asyncio
import functools
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def retry(
    attempts: int = 3, delay: float = 1.0, backoff: float = 2.0, exceptions: tuple[type[Exception], ...] = (Exception,)
):
    """Retry decorator with exponential backoff.

    Args:
        attempts: Maximum number of attempts.
        delay: Initial delay between retries in seconds.
        backoff: Multiplier for the delay after each failed attempt.
        exceptions: Tuple of exceptions to catch and retry on.
    """

    def decorator(func: Callable[..., Any]):
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception = None  # 保存最後一次發生的例外
            current_delay = delay  # 目前的等待延遲（秒）
            for attempt in range(attempts):  # 依序嘗試最多 attempts 次
                try:
                    return await func(*args, **kwargs)  # 執行被裝飾的非同步函式
                except exceptions as e:  # 捕捉指定的例外並重試
                    last_exception = e
                    if attempt < attempts - 1:  # 還有剩餘重試次數
                        wait = current_delay * (backoff**attempt)  # 計算指數退避等待時間
                        # 如果是 HTTP 429 或 OpenAI Rate Limit，可以增加等待時間
                        if hasattr(e, "status_code") and e.status_code == 429:
                            wait = max(wait, 10.0)  # 速率限制時至少等待 10 秒

                        import logging

                        logging.warning(f"Attempt {attempt + 1}/{attempts} failed: {e}. Retrying in {wait:.2f}s...")
                        await asyncio.sleep(wait)  # 非同步等待後再重試
                    else:
                        raise last_exception  # 最後一次失敗，重新拋出例外
            return None  # Should not reach here

        return wrapper

    return decorator
