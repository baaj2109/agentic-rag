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
NODE_NAMES: tuple[str, ...] = (
    "planner",
    "auto_decompose",
    "agent",
    "execute_tool",
    "reflect",
)

# Nodes that carry the ReAct loop itself. Removing them leaves the graph with no
# way to make progress, so they may not be disabled.
REQUIRED_NODES: frozenset[str] = frozenset({"agent", "execute_tool"})

# What a disabled node does instead of running. ``plan_reset`` nodes must also
# clear the plan so the agent falls back to its own reasoning.
NODE_BYPASS: dict[str, str] = {
    "planner": "plan_reset",
    "auto_decompose": "empty",
    "reflect": "accept_answer",
}


def _as_name_set(value: Any) -> set[str]:
    """Normalise a name collection, accepting ``"a,b"`` as well as a list."""
    if value is None:
        return set()
    if isinstance(value, str):
        return {part.strip() for part in value.split(",") if part.strip()}
    return {str(part).strip() for part in value if str(part).strip()}


class GraphSpec(BaseModel):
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

    model_config = {"extra": "forbid"}

    name: str = "default"
    disabled_nodes: frozenset[str] = frozenset()
    disabled_tools: frozenset[str] = frozenset()
    rewrite_enabled: bool = True
    rewrite_verify: Literal["off", "heuristic", "verify"] = "verify"
    rewrite_verify_retries: int = Field(default=1, ge=0, le=3)
    sub_agent_max_steps: int = Field(default=5, ge=1)
    max_auto_decompose: int = Field(default=2, ge=0)
    max_reflect_failures: int = Field(default=3, ge=1)
    max_premature_submits: int = Field(default=3, ge=1)
    max_steps: int = Field(default=40, ge=1)

    @field_validator("disabled_nodes", "disabled_tools", mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        """Accept ``"a,b"`` as well as a real collection."""
        if isinstance(value, str):
            return _as_name_set(value)
        return value

    @field_validator("disabled_nodes")
    @classmethod
    def _check_nodes(cls, value: frozenset[str]) -> frozenset[str]:
        unknown = value - set(NODE_NAMES)
        if unknown:
            raise ValueError(
                f"unknown node(s) {sorted(unknown)}; valid nodes: {list(NODE_NAMES)}"
            )
        required = value & REQUIRED_NODES
        if required:
            raise ValueError(
                f"cannot disable required node(s) {sorted(required)}; "
                f"they carry the ReAct loop"
            )
        return value

    # === Queries ===

    def is_node_enabled(self, node: str) -> bool:
        """Whether ``node`` runs normally (as opposed to being bypassed)."""
        return node not in self.disabled_nodes

    def is_tool_enabled(self, tool: str) -> bool:
        """Whether ``tool`` is exposed to the model and allowed to execute."""
        return tool not in self.disabled_tools

    def active_nodes(self) -> list[str]:
        """Node names that run, in entry order."""
        return [n for n in NODE_NAMES if self.is_node_enabled(n)]

    def skipped_nodes(self) -> list[str]:
        """Node names that are bypassed, in entry order."""
        return [n for n in NODE_NAMES if not self.is_node_enabled(n)]

    # === Loading & merging ===

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, name: str = "") -> "GraphSpec":
        """Build a spec from a plain mapping, as found in a profile file."""
        payload = dict(data)
        payload.pop("name", None)
        if name:
            payload["name"] = name
        # Round-trip through JSON so YAML/JSON values satisfy the validators
        # (frozenset fields, comma-separated strings) exactly as if typed.
        return cls.model_validate(json.loads(json.dumps(payload, default=list)))

    @classmethod
    def from_file(cls, path: str | Path) -> "GraphSpec":
        """Load a spec from a YAML or JSON profile file."""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix in {".yaml", ".yml"}:
            import yaml

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a mapping, got {type(data).__name__}")
        return cls.from_dict(data, name=str(data.get("name") or path.stem))

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "GraphSpec":
        """Build a spec from the environment (``.env`` by default).

        Recognised settings: ``agent_profile``, ``agent_disabled_nodes``,
        ``agent_disabled_tools``, ``agent_rewrite_enabled``,
        ``agent_rewrite_verify``, ``agent_rewrite_verify_retries``. A named
        profile is applied first, so inline settings can only add to it.
        """
        if env is None:
            from agentic_rag.config import settings

            env = {
                "agent_profile": settings.agent_profile,
                "agent_disabled_nodes": settings.agent_disabled_nodes,
                "agent_disabled_tools": settings.agent_disabled_tools,
                "agent_rewrite_enabled": str(settings.agent_rewrite_enabled),
                "agent_rewrite_verify": settings.agent_rewrite_verify,
                "agent_rewrite_verify_retries": str(settings.agent_rewrite_verify_retries),
            }

        spec = cls()
        profile = env.get("agent_profile")
        if profile:
            spec = spec.with_profile(profile)
        if env.get("agent_disabled_nodes"):
            spec = spec.merged(disabled_nodes=env["agent_disabled_nodes"])
        if env.get("agent_disabled_tools"):
            spec = spec.merged(disabled_tools=env["agent_disabled_tools"])
        rewrite = env.get("agent_rewrite_enabled")
        if rewrite not in (None, ""):
            spec = spec.merged(
                rewrite_enabled=str(rewrite).strip().lower() not in {"0", "false", "no"}
            )
        verify = env.get("agent_rewrite_verify")
        if verify not in (None, ""):
            spec = spec.merged(rewrite_verify=str(verify).strip().lower())
        retries = env.get("agent_rewrite_verify_retries")
        if retries not in (None, ""):
            spec = spec.merged(rewrite_verify_retries=int(retries))
        return spec

    def with_profile(self, name: str) -> "GraphSpec":
        """Return a copy of this spec overlaid with a named profile.

        Profile files are looked up as ``profiles/<name>.yaml`` then
        ``profiles/<name>.json``, relative to the repository root.
        """
        for candidate in profile_candidates(name):
            if candidate.is_file():
                return self.merged(GraphSpec.from_file(candidate))
        raise FileNotFoundError(
            f"profile {name!r} not found; looked for {', '.join(str(c) for c in profile_candidates(name))}"
        )

    def merged(self, *others: "GraphSpec | dict[str, Any] | None", **kwargs: Any) -> "GraphSpec":
        """Return a new spec with ``others`` (and ``kwargs``) layered on top.

        Collections are unioned for ``disabled_nodes``/``disabled_tools`` so a
        profile can only ever add restrictions; scalars are overridden.
        """
        data = self.model_dump()
        data["disabled_nodes"] = set(self.disabled_nodes)
        data["disabled_tools"] = set(self.disabled_tools)
        for other in (*others, kwargs or None):
            if other is None:
                continue
            patch = other.model_dump() if isinstance(other, GraphSpec) else dict(other)
            for key in ("disabled_nodes", "disabled_tools"):
                # Collections only ever grow: an empty overlay must not erase
                # restrictions inherited from an earlier layer.
                extra = _as_name_set(patch.get(key))
                if extra:
                    data[key] = set(data.get(key) or set()) | extra
                data.setdefault(key, set())
            for key, value in patch.items():
                if key in ("disabled_nodes", "disabled_tools"):
                    continue
                if value is not None:
                    data[key] = value
        return GraphSpec.model_validate(data)

    def describe(self) -> str:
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


def profile_candidates(name: str) -> Iterable[Path]:
    """Yield the search paths for a named profile, in priority order."""
    stem = name.removesuffix(".yaml").removesuffix(".yml").removesuffix(".json")
    root = Path(__file__).resolve().parents[3]
    for base in (root / "profiles", Path.cwd() / "profiles", Path.cwd()):
        yield from (base / f"{stem}.yaml", base / f"{stem}.yml", base / f"{stem}.json")


def resolve_spec(spec: "GraphSpec | dict[str, Any] | None" = None) -> GraphSpec:
    """Normalise any accepted spec input into a validated :class:`GraphSpec`.

    ``None`` loads the environment profile so ``.env`` alone is enough to change
    the graph's shape.
    """
    if spec is None:
        return GraphSpec.from_env()
    if isinstance(spec, GraphSpec):
        return spec
    return GraphSpec.from_dict(spec)


def apply_tool_policy(prompt: str, disabled: set[str] | frozenset[str], enabled_tools: set[str] | None = None) -> str:
    """Remove prompt text that advertises tools disabled by the spec."""
    import re

    disabled = set(disabled or ())
    if not disabled:
        return prompt
    if enabled_tools is None:
        enabled_tools = set()

    def _refs(line: str, name: str) -> bool:
        return re.search(rf"`{re.escape(name)}(?:\([^`]*\))?`", line) is not None

    if "ask_user" in disabled:
        prompt = prompt.replace(
            "Call `ask_user(path)` to confirm, then `set_base_path`.",
            "Call `set_base_path` directly (no confirmation tool is available).",
        )

    kept = []
    for line in prompt.split("\n"):
        mentions_disabled = any(_refs(line, tool) for tool in disabled)
        mentions_enabled = any(
            _refs(line, tool) for tool in enabled_tools if tool not in disabled
        )
        if mentions_disabled and not mentions_enabled:
            continue
        kept.append(line)
    prompt = "\n".join(kept)

    m = re.search(r"<available_tools>(.*?)</available_tools>", prompt, re.DOTALL)
    if m:
        names = [n.strip() for n in m.group(1).split(",") if n.strip()]
        prompt = (
            prompt[: m.start(1)]
            + ", ".join(n for n in names if n not in disabled)
            + prompt[m.end(1):]
        )
    return prompt
