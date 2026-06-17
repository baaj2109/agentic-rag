from __future__ import annotations

import asyncio
import functools
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")

def retry(
    attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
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
            last_exception = None
            current_delay = delay
            for attempt in range(attempts):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < attempts - 1:
                        wait = current_delay * (backoff ** attempt)
                        # 如果是 HTTP 429 或 OpenAI Rate Limit，可以增加等待時間
                        if hasattr(e, "status_code") and e.status_code == 429:
                            wait = max(wait, 10.0)
                        
                        import logging
                        logging.warning(f"Attempt {attempt + 1}/{attempts} failed: {e}. Retrying in {wait:.2f}s...")
                        await asyncio.sleep(wait)
                    else:
                        raise last_exception
            return None # Should not reach here
        return wrapper
    return decorator
