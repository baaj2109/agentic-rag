from __future__ import annotations

import re
from typing import Any

from agentic_rag.config import settings

# 用於識別潛在敏感資訊的 Regex 模式
_PII_PATTERNS = {
    "api_key": re.compile(r"(?:sk-|key-)[a-zA-Z0-9]{20,}", re.IGNORECASE),
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", re.IGNORECASE),
}


def _mask_pii(data: Any) -> Any:
    """遞迴掃描並遮蔽資料中的 PII (個人隱私資訊)。"""
    if isinstance(data, str):
        masked = data
        for name, pattern in _PII_PATTERNS.items():
            masked = pattern.sub(f"[MASKED_{name.upper()}]", masked)  # 遮蔽敏感資訊
        return masked
    if isinstance(data, dict):
        return {k: _mask_pii(v) for k, v in data.items()}  # 遞迴處理字典
    if isinstance(data, list):
        return [_mask_pii(i) for i in data]  # 遞迴處理列表
    return data  # 其他型別原樣回傳


class TracingClient:
    """Langfuse v4 觀測包裝，用於 LLM 呼叫、嵌入和 Agent 流程追蹤。

    當 ``settings.langfuse_enabled`` 為 ``False`` 時所有方法都是 no-op，
    因此呼叫端可以無條件呼叫。
    """

    def __init__(self):
        self._client = None
        self._observations: list = []  # 嵌套的 observation 堆疊

    def _ensure(self):
        """Lazy-initialize the Langfuse client if enabled.

        Returns:
            Langfuse | None: The initialized client or None if disabled.
        """
        if self._client is None and settings.langfuse_enabled:
            from langfuse import Langfuse

            host = settings.langfuse_base_url or settings.langfuse_host  # 取得主機位址
            self._client = Langfuse(
                secret_key=settings.langfuse_secret_key, public_key=settings.langfuse_public_key, host=host
            )  # 建立 Langfuse 客戶端
        return self._client  # 回傳客戶端（可能為 None）

    def start_trace(self, name: str, input: Any = None, metadata: dict | None = None) -> LangfuseObs | None:
        """建立一個頂層 trace，回傳 observation handle。

        Args:
            name: trace 名稱。
            input: 輸入資料。
            metadata: 附加元資料。

        Returns:
            observation handle，可用來建立子 observation 或結束。
        """
        lf = self._ensure()
        if not lf:
            return None  # 追蹤未啟用
        obs = lf.start_observation(
            name=name, as_type="trace", input=_mask_pii(input), metadata=metadata or {}
        )  # 建立頂層 trace
        # 建立封裝對象，內部會處理 stack 管理
        return LangfuseObs(obs, self)  # 回傳 observation handle

    def _start_child(
        self,
        parent,
        name: str,
        as_type: str = "span",
        input: Any = None,
        output: Any = None,
        model: str | None = None,
        usage_details: dict | None = None,
        metadata: dict | None = None,
        completion_start_time: Any = None,
    ) -> LangfuseObs | None:
        """Create a child observation under a parent."""
        if parent is None:
            return None  # 無父節點
        kwargs: dict = {
            "name": name,
            "as_type": as_type,
            "input": _mask_pii(input),  # 遮蔽輸入
            "output": _mask_pii(output),  # 遮蔽輸出
            "metadata": metadata or {},
        }
        if completion_start_time is not None:
            kwargs["completion_start_time"] = completion_start_time  # 記錄完成開始時間
        if as_type == "generation":
            if model:
                kwargs["model"] = model  # 設定模型
            if usage_details:
                kwargs["usage_details"] = usage_details  # 設定用量
        obs = parent.start_observation(**kwargs)  # 建立子 observation
        if output is not None:
            obs.end()  # 若已有輸出則立即結束
            return None

        return LangfuseObs(obs, self)  # 回傳 handle

    async def ashutdown(self):
        """Flush and shut down the Langfuse client (sync flush in v4)."""
        lf = self._ensure()
        if lf:
            lf.flush()  # 刷新資料
        # 清除所有殘留的觀測對象，防止記憶體洩漏
        self._observations.clear()  # 清空觀測堆疊


class LangfuseObs:
    """Langfuse observation handle，支援巢狀 tracing。"""

    def __init__(self, obs, client: TracingClient):
        self._obs = obs
        self._client = client
        # 將自己加入 Client 的追蹤堆疊
        client._observations.append(self)  # 加入追蹤堆疊

    def start_generation(
        self, name: str, model: str, input: Any = None, metadata: dict | None = None
    ) -> LangfuseObs | None:
        """Start a generation observation (before the API call).

        Call ``.end(output=..., usage=...)`` on the returned handle after
        the API completes to record latency correctly.

        Args:
            name: Generation name.
            model: Model identifier.
            input: Input data (messages, tools, etc.).
            metadata: Additional metadata.

        Returns:
            LangfuseObs | None: Handle to end later, or None if tracing disabled.
        """
        return self._client._start_child(
            self._obs, name=name, as_type="generation", model=model, input=input, output=None, metadata=metadata
        )  # 建立生成 observation

    def span(
        self, name: str, input: Any = None, output: Any = None, metadata: dict | None = None
    ) -> LangfuseObs | None:
        """記錄一個 span（工具執行、反思等）。"""
        return self._client._start_child(
            self._obs, name=name, as_type="span", input=input, output=output, metadata=metadata
        )  # 建立 span observation

    def end(self, output: Any = None, usage: dict | None = None, metadata: dict | None = None):
        """結束這個 observation 並從堆疊中移除。"""
        if output is not None or usage is not None or metadata is not None:
            kwargs: dict = {}
            if output is not None:
                kwargs["output"] = _mask_pii(output)  # 遮蔽輸出
            if usage is not None:
                kwargs["usage_details"] = usage  # 記錄用量
            if metadata is not None:
                kwargs["metadata"] = metadata  # 記錄元資料
            self._obs.update(**kwargs)  # 更新 observation
        self._obs.end()  # 結束 observation
        # 從堆疊中移除自己
        if self in self._client._observations:
            self._client._observations.remove(self)  # 從堆疊移除


_TRACER = TracingClient()


def get_tracer() -> TracingClient:
    """Return the global TracingClient instance.

    Returns:
        TracingClient: The shared tracer.
    """
    return _TRACER
