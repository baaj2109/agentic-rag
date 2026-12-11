"""Declarative configuration for the agent graph's nodes, tools and budgets.

Everything the graph exposes as a switch lives in :class:`GraphSpec`, so an
experiment can be expressed as data instead of a code edit::

    # .env — a named experiment, optionally trimmed inline
    agent_profile = "frames_local"
    agent_disabled_tools = "web_search"
    agent_rewrite_enabled = false

    # or in code
    AgentGraph(spec=GraphSpec(disabled_tools={"ask_user"}))

Precedence, lowest to highest: built-in defaults → profile file → ``.env`` /
environment → explicit constructor keyword arguments.

Disabled nodes are *not* spliced out of the topology. The node stays registered
so routers and edges are untouched, but the graph calls a documented bypass
instead (see :data:`NODE_BYPASS`), which keeps the diagram stable and removes
the risk of rewiring edges. ``agentic-rag graph`` marks skipped nodes so the
rendered flow still tells the truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, Field, field_validator

# Every node registered by AgentGraph._build_graph(), in entry order.
# AgentGraph._build_graph() 註冊的所有節點，按入口順序排列
NODE_NAMES: tuple[str, ...] = ("planner", "auto_decompose", "agent", "execute_tool", "reflect")

# Nodes that carry the ReAct loop itself. Removing them leaves the graph with no
# way to make progress, so they may not be disabled.
# 承載 ReAct 循環的核心節點，不可禁用（否則圖無法推進）
REQUIRED_NODES: frozenset[str] = frozenset({"agent", "execute_tool"})

# What a disabled node does instead of running. ``plan_reset`` nodes must also
# clear the plan so the agent falls back to its own reasoning.
# 節點被禁用時的替代行爲：planner 重置計劃，auto_decompose 返回空，reflect 直接接受答案
NODE_BYPASS: dict[str, str] = {"planner": "plan_reset", "auto_decompose": "empty", "reflect": "accept_answer"}


def _as_name_set(value: Any) -> set[str]:  # 將名稱集合規範化，支持 "a,b" 字符串或列表
    """Normalise a name collection, accepting ``"a,b"`` as well as a list."""
    if value is None:
        return set()  # None 視爲空集合
    if isinstance(value, str):
        return {part.strip() for part in value.split(",") if part.strip()}  # 逗號分隔字符串拆分爲集合
    return {str(part).strip() for part in value if str(part).strip()}  # 其他可迭代對象轉爲字符串集合


class GraphSpec(BaseModel):  # 圖規格：控制哪些節點/工具啓用及各項預算
    """Which parts of the graph run, and with what budgets.

    Attributes:
        name: Profile name, for logging and ``--profile`` lookups.
        disabled_nodes: Node names to bypass. See :data:`NODE_NAMES`.
        disabled_tools: Tool names to hide from the model and reject at
            execution time.
        rewrite_enabled: Whether ``query()`` rewrites the incoming question
            before planning. When false the raw question is used as-is.
        rewrite_verify: How a rewrite is checked against the original question.
            ``off`` skips verification, ``heuristic`` applies only the
            deterministic checks, ``verify`` additionally asks the model to
            arbitrate a violation. Only meaningful when ``rewrite_enabled``.
        rewrite_verify_retries: How many times to re-ask for a rewrite with the
            rejection reasons before falling back to the original question.
        sub_agent_max_steps: Steps each SubAgent may take per sub-question.
        max_auto_decompose: How many times the planner may route to
            auto_decompose.
        max_reflect_failures: Reflect rejections before the run is forced to
            end.
        max_premature_submits: Consecutive premature ``submit_answer`` calls
            tolerated before the answer is handed to reflect instead.
        max_steps: Default per-query step budget.
    """

    model_config = {"extra": "forbid"}  # 禁止未聲明字段，防止拼寫錯誤

    name: str = "default"  # 配置名稱，用於日誌與 --profile 查找
    disabled_nodes: frozenset[str] = frozenset()  # 被旁路的節點名稱集合
    disabled_tools: frozenset[str] = frozenset()  # 被隱藏且拒絕執行的工具名稱集合
    rewrite_enabled: bool = True  # query() 是否在規劃前重寫問題
    rewrite_verify: Literal["off", "heuristic", "verify"] = "verify"  # 重寫校驗方式
    rewrite_verify_retries: int = Field(default=1, ge=0, le=3)  # 重寫被拒後重試次數
    sub_agent_max_steps: int = Field(default=5, ge=1)  # 每個 SubAgent 處理子問題的最大步數
    max_auto_decompose: int = Field(default=2, ge=0)  # planner 可路由到 auto_decompose 的次數上限
    max_reflect_failures: int = Field(default=3, ge=1)  # reflect 拒絕次數上限，超限強制結束
    max_premature_submits: int = Field(default=3, ge=1)  # 連續過早 submit_answer 的容忍次數
    max_steps: int = Field(default=40, ge=1)  # 每次查詢的默認步數預算

    @field_validator("disabled_nodes", "disabled_tools", mode="before")  # 輸入前將字符串拆分爲集合
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        """Accept ``"a,b"`` as well as a real collection."""
        if isinstance(value, str):
            return _as_name_set(value)
        return value

    @field_validator("disabled_nodes")  # 校驗節點名稱合法性與必需節點保護
    @classmethod
    def _check_nodes(cls, value: frozenset[str]) -> frozenset[str]:
        unknown = value - set(NODE_NAMES)  # 未知節點名檢查
        if unknown:
            raise ValueError(f"unknown node(s) {sorted(unknown)}; valid nodes: {list(NODE_NAMES)}")
        required = value & REQUIRED_NODES  # 不允許禁用承載 ReAct 循環的節點
        if required:
            raise ValueError(f"cannot disable required node(s) {sorted(required)}; they carry the ReAct loop")
        return value

    # === Queries ===

    def is_node_enabled(self, node: str) -> bool:  # 節點是否正常運行（未被旁路）
        """Whether ``node`` runs normally (as opposed to being bypassed)."""
        return node not in self.disabled_nodes

    def is_tool_enabled(self, tool: str) -> bool:  # 工具是否暴露給模型且允許執行
        """Whether ``tool`` is exposed to the model and allowed to execute."""
        return tool not in self.disabled_tools

    def active_nodes(self) -> list[str]:  # 正常運行的節點名，按入口順序
        """Node names that run, in entry order."""
        return [n for n in NODE_NAMES if self.is_node_enabled(n)]

    def skipped_nodes(self) -> list[str]:  # 被旁路的節點名，按入口順序
        """Node names that are bypassed, in entry order."""
        return [n for n in NODE_NAMES if not self.is_node_enabled(n)]

    # === Loading & merging ===

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, name: str = ""
    ) -> "GraphSpec":  # 從普通映射構建規格（如 profile 文件內容）
        """Build a spec from a plain mapping, as found in a profile file."""
        payload = dict(data)  # 複製避免修改原數據
        payload.pop("name", None)  # 移除 name 字段，稍後按需設置
        if name:
            payload["name"] = name  # 覆蓋名稱
        # Round-trip through JSON so YAML/JSON values satisfy the validators
        # (frozenset fields, comma-separated strings) exactly as if typed.
        return cls.model_validate(
            json.loads(json.dumps(payload, default=list))
        )  # JSON 往返以滿足校驗器（frozenset/逗號字符串）

    @classmethod
    def from_file(cls, path: str | Path) -> "GraphSpec":  # 從 YAML/JSON profile 文件加載規格
        """Load a spec from a YAML or JSON profile file."""
        path = Path(path)  # 轉爲 Path 對象
        text = path.read_text(encoding="utf-8")  # 讀取文件內容
        if path.suffix in {".yaml", ".yml"}:  # YAML 分支
            import yaml  # 延遲導入 yaml

            data = yaml.safe_load(text) or {}  # 解析 YAML，空文件視爲空字典
        else:
            data = json.loads(text)  # JSON 分支
        if not isinstance(data, dict):  # 必須是映射類型
            raise ValueError(f"{path} must contain a mapping, got {type(data).__name__}")  # 類型錯誤提示
        return cls.from_dict(data, name=str(data.get("name") or path.stem))  # 構建規格，名稱取文件 stem

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "GraphSpec":  # 從環境變量/.env 構建規格
        """Build a spec from the environment (``.env`` by default).

        Recognised settings: ``agent_profile``, ``agent_disabled_nodes``,
        ``agent_disabled_tools``, ``agent_rewrite_enabled``,
        ``agent_rewrite_verify``, ``agent_rewrite_verify_retries``. A named
        profile is applied first, so inline settings can only add to it.
        """
        if env is None:  # 默認從 settings 讀取環境變量
            from agentic_rag.config import settings

            env = {
                "agent_profile": settings.agent_profile,
                "agent_disabled_nodes": settings.agent_disabled_nodes,
                "agent_disabled_tools": settings.agent_disabled_tools,
                "agent_rewrite_enabled": str(settings.agent_rewrite_enabled),
                "agent_rewrite_verify": settings.agent_rewrite_verify,
                "agent_rewrite_verify_retries": str(settings.agent_rewrite_verify_retries),
            }

        spec = cls()  # 起始爲默認規格
        profile = env.get("agent_profile")  # 先應用命名 profile（可被內聯設置追加）
        if profile:
            spec = spec.with_profile(profile)  # 疊加 profile 文件配置
        if env.get("agent_disabled_nodes"):
            spec = spec.merged(disabled_nodes=env["agent_disabled_nodes"])  # 合併禁用節點
        if env.get("agent_disabled_tools"):
            spec = spec.merged(disabled_tools=env["agent_disabled_tools"])  # 合併禁用工具
        rewrite = env.get("agent_rewrite_enabled")
        if rewrite not in (None, ""):
            spec = spec.merged(rewrite_enabled=str(rewrite).strip().lower() not in {"0", "false", "no"})  # 解析布爾開關
        verify = env.get("agent_rewrite_verify")
        if verify not in (None, ""):
            spec = spec.merged(rewrite_verify=str(verify).strip().lower())  # 設置校驗方式
        retries = env.get("agent_rewrite_verify_retries")
        if retries not in (None, ""):
            spec = spec.merged(rewrite_verify_retries=int(retries))  # 設置重試次數
        return spec

    def with_profile(self, name: str) -> "GraphSpec":  # 返回疊加了命名 profile 的副本
        """Return a copy of this spec overlaid with a named profile.

        Profile files are looked up as ``profiles/<name>.yaml`` then
        ``profiles/<name>.json``, relative to the repository root.
        """
        for candidate in profile_candidates(name):  # 依次嘗試候選 profile 文件路徑
            if candidate.is_file():
                return self.merged(GraphSpec.from_file(candidate))  # 找到文件則疊加並返回
        raise FileNotFoundError(
            f"profile {name!r} not found; looked for {', '.join(str(c) for c in profile_candidates(name))}"
        )

    def merged(
        self, *others: "GraphSpec | dict[str, Any] | None", **kwargs: Any
    ) -> "GraphSpec":  # 疊加多個規格/字典/關鍵字參數
        """Return a new spec with ``others`` (and ``kwargs``) layered on top.

        Collections are unioned for ``disabled_nodes``/``disabled_tools`` so a
        profile can only ever add restrictions; scalars are overridden.
        """
        data = self.model_dump()  # 當前規格轉爲字典作爲基礎
        data["disabled_nodes"] = set(self.disabled_nodes)  # 轉爲可變集合以便合併
        data["disabled_tools"] = set(self.disabled_tools)  # 轉爲可變集合以便合併
        for other in (*others, kwargs or None):  # 依次疊加每個覆蓋層
            if other is None:
                continue  # 跳過 None
            patch = other.model_dump() if isinstance(other, GraphSpec) else dict(other)  # 統一爲字典
            for key in ("disabled_nodes", "disabled_tools"):
                # Collections only ever grow: an empty overlay must not erase
                # restrictions inherited from an earlier layer.
                extra = _as_name_set(patch.get(key))  # 解析覆蓋層中的集合
                if extra:
                    data[key] = set(data.get(key) or set()) | extra  # 集合只增不減（並集）
                data.setdefault(key, set())  # 確保字段存在
            for key, value in patch.items():
                if key in ("disabled_nodes", "disabled_tools"):
                    continue  # 集合字段已處理，跳過
                if value is not None:
                    data[key] = value  # 標量字段直接覆蓋
        return GraphSpec.model_validate(data)  # 校驗並返回新規格

    def describe(self) -> str:  # 供 CLI 使用的單行摘要
        """One-line-per-setting summary for the CLI."""
        lines = [f"profile: {self.name}"]
        for label, value in (
            ("disabled nodes", sorted(self.disabled_nodes) or "none"),
            ("disabled tools", sorted(self.disabled_tools) or "none"),
            ("rewrite", "on" if self.rewrite_enabled else "off"),
            ("rewrite verify", self.rewrite_verify),
            ("rewrite verify retries", self.rewrite_verify_retries),
            ("sub_agent_max_steps", self.sub_agent_max_steps),
            ("max_auto_decompose", self.max_auto_decompose),
            ("max_reflect_failures", self.max_reflect_failures),
            ("max_premature_submits", self.max_premature_submits),
            ("max_steps", self.max_steps),
        ):
            lines.append(f"  {label}: {value}")
        return "\n".join(lines)


def profile_candidates(name: str) -> Iterable[Path]:  # 按優先級生成命名 profile 的搜索路徑
    """Yield the search paths for a named profile, in priority order."""
    stem = name.removesuffix(".yaml").removesuffix(".yml").removesuffix(".json")  # 去掉擴展名後綴
    root = Path(__file__).resolve().parents[3]  # 倉庫根目錄（src/agentic_rag/agent -> parents[3]）
    for base in (root / "profiles", Path.cwd() / "profiles", Path.cwd()):  # 依次在 profiles/ 與當前目錄查找
        yield from (base / f"{stem}.yaml", base / f"{stem}.yml", base / f"{stem}.json")


def resolve_spec(spec: "GraphSpec | dict[str, Any] | None" = None) -> GraphSpec:  # 將任意輸入規範化爲 GraphSpec
    """Normalise any accepted spec input into a validated :class:`GraphSpec`.

    ``None`` loads the environment profile so ``.env`` alone is enough to change
    the graph's shape.
    """
    if spec is None:
        return GraphSpec.from_env()  # None 時從環境加載 profile
    if isinstance(spec, GraphSpec):
        return spec  # 已是規格，直接返回
    return GraphSpec.from_dict(spec)  # 字典轉規格


def apply_tool_policy(
    prompt: str, disabled: set[str] | frozenset[str], enabled_tools: set[str] | None = None
) -> str:  # 從 prompt 中移除禁用工具的廣告文本
    """Remove prompt text that advertises tools disabled by the spec."""
    import re  # 延遲導入正則模塊

    disabled = set(disabled or ())  # 規範化爲集合
    if not disabled:
        return prompt  # 無禁用工具，原樣返回
    if enabled_tools is None:
        enabled_tools = set()  # 默認無啓用工具集合

    def _refs(line: str, name: str) -> bool:
        return re.search(rf"`{re.escape(name)}(?:\([^`]*\))?`", line) is not None  # 行內是否引用了該工具名

    if "ask_user" in disabled:
        prompt = prompt.replace(
            "Call `ask_user(path)` to confirm, then `set_base_path`.",
            "Call `set_base_path` directly (no confirmation tool is available).",
        )  # ask_user 被禁用時，提示改爲直接調用 set_base_path

    kept = []
    for line in prompt.split("\n"):  # 逐行過濾廣告禁用工具的文本
        mentions_disabled = any(_refs(line, tool) for tool in disabled)  # 是否提及禁用工具
        mentions_enabled = any(
            _refs(line, tool) for tool in enabled_tools if tool not in disabled
        )  # 是否同時提及啓用工具
        if mentions_disabled and not mentions_enabled:
            continue  # 僅提及禁用工具的行丟棄
        kept.append(line)
    prompt = "\n".join(kept)  # 重組過濾後的 prompt

    m = re.search(r"<available_tools>(.*?)</available_tools>", prompt, re.DOTALL)  # 查找可用工具列表標籤
    if m:
        names = [n.strip() for n in m.group(1).split(",") if n.strip()]  # 解析逗號分隔的工具名
        prompt = (
            prompt[: m.start(1)] + ", ".join(n for n in names if n not in disabled) + prompt[m.end(1) :]
        )  # 移除禁用工具名
    return prompt  # 返回清理後的 prompt
