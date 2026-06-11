from __future__ import annotations

from typing import Any

from agentic_rag.config import settings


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
            host = settings.langfuse_base_url or settings.langfuse_host
            self._client = Langfuse(
                secret_key=settings.langfuse_secret_key,
                public_key=settings.langfuse_public_key,
                host=host,
            )
        return self._client

    def start_trace(
        self, name: str, input: Any = None, metadata: dict | None = None,
    ) -> LangfuseObs | None:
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
            return None
        obs = lf.start_observation(
            name=name,
            as_type="trace",
            input=input,
            metadata=metadata or {},
        )
        self._observations.append(obs)
        return LangfuseObs(obs, self)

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
    ) -> LangfuseObs | None:
        """Create a child observation under a parent.

        Args:
            parent: Parent observation handle.
            name: Name of the child observation.
            as_type: Type of observation ("span" or "generation").
            input: Input data.
            output: Output data (if provided, ends the observation immediately).
            model: Model name (for generations).
            usage_details: Token usage (for generations).
            metadata: Additional metadata.

        Returns:
            LangfuseObs | None: Child observation handle, or None if output was provided.
        """
        if parent is None:
            return None
        kwargs: dict = {
            "name": name,
            "as_type": as_type,
            "input": input,
            "output": output,
            "metadata": metadata or {},
        }
        if as_type == "generation":
            if model:
                kwargs["model"] = model
            if usage_details:
                kwargs["usage_details"] = usage_details
        obs = parent.start_observation(**kwargs)
        if output is not None:
            obs.end()
        else:
            self._observations.append(obs)
        return LangfuseObs(obs, self) if output is None else None

    async def ashutdown(self):
        """Flush and shut down the Langfuse client (sync flush in v4)."""
        lf = self._ensure()
        if lf:
            lf.flush()


class LangfuseObs:
    """Langfuse observation handle，支援巢狀 tracing。"""

    def __init__(self, obs, client: TracingClient):
        self._obs = obs
        self._client = client

    def generation(
        self,
        name: str,
        model: str,
        input: Any = None,
        output: Any = None,
        usage: dict | None = None,
        metadata: dict | None = None,
    ) -> LangfuseObs | None:
        """記錄一個 LLM generation（chat completion 或 embedding）。"""
        return self._client._start_child(
            self._obs,
            name=name,
            as_type="generation",
            model=model,
            input=input,
            output=output,
            usage_details=usage,
            metadata=metadata,
        )

    def span(
        self,
        name: str,
        input: Any = None,
        output: Any = None,
        metadata: dict | None = None,
    ) -> LangfuseObs | None:
        """記錄一個 span（工具執行、反思等）。"""
        return self._client._start_child(
            self._obs,
            name=name,
            as_type="span",
            input=input,
            output=output,
            metadata=metadata,
        )

    def end(self, output: Any = None):
        """結束這個 observation。"""
        if output is not None:
            self._obs.update(output=output)
        self._obs.end()


_TRACER = TracingClient()


def get_tracer() -> TracingClient:
    """Return the global TracingClient instance.

    Returns:
        TracingClient: The shared tracer.
    """
    return _TRACER
