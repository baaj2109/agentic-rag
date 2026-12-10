# Agentic RAG

A multi-provider, multi-interface Agentic RAG service that uses an LLM-driven ReAct loop for true autonomous agency.

[中文](README.md)

## Architecture

```
User → [CLI / API / Web UI]
                │
                ▼
       ┌──────────────────────────────────────┐
       │           AgentGraph (LangGraph)      │
       │                                      │
       │  query() → rewrite → planner(+discover)
       │                │
       │                ▼
       │         auto_decompose (optional)
       │                │
       │                ▼
       │  ┌─── ReAct Loop ───┐
       │  │  agent ──→ execute_tool
       │  │    ↑           │     │
       │  │    │           ▼     │
       │  │    └──── reflect ◄───┘
       │  │          │
       │  │     SUFFICIENT? ──→ END
       │  └──────────────────────┘
       └──────────────────────────────────────┘
                │
     ┌──────────┼──────────┐
     ▼          ▼          ▼
  retrieve   web_search  calculator
     │
     ▼
  Vector Store ←─── Document Ingestion
     │                      │
     ▼                      ▼
  Embedding            Loader/Chunker
(OpenAI/Ollama)       (PDF/MD/Web)
```

**Core concept**: At each step the LLM autonomously decides whether to "search the knowledge base", "search the web", "calculate", or "give the final answer" — an AutoGPT-like think-act loop.

> For a more complete interactive architecture (GraphSpec, multi-hop decomposition, state machine, etc.) see [docs/archify/](docs/archify/).

## Benchmark Results (TSV)

Test dataset: [google/frames-benchmark](https://huggingface.co/datasets/google/frames-benchmark) (824 questions), exported as `~/Downloads/agent_question.tsv`; sample of 50 queries:

| Metric | Value |
|--------|-------|
| Model | OpenCode Go `mimo-v2.6-flash` |
| Avg accuracy | 62.0% |
| Avg latency | 227.7 s |
| Avg iterations | 8.0 |

> Command: `uv run agentic-rag eval-tsv ~/Downloads/agent_question.tsv --limit 50`

## Project Structure

```
agentic_rag/
├── pyproject.toml
├── .env / .env.example
└── src/agentic_rag/
    ├── config.py          # Pydantic settings (supports .env)
    ├── models/schemas.py  # Document, Chunk, AgentState, etc.
    ├── ingestion/
    │   ├── loader.py      # Load PDF / TXT / MD / web pages / directories
    │   └── chunker.py     # Text splitting (configurable size/overlap)
    ├── storage/
    │   └── vector_store.py # ChromaDB vector store
    ├── llm/
    │   └── client.py      # OpenAI / Anthropic / Ollama / OpenCode abstraction
    ├── agent/
    │   ├── graph.py       # LangGraph ReAct loop (agent ↔ tool)
    │   ├── graph_spec.py  # GraphSpec: declarative node/tool/step budgets
    │   ├── rewrite.py     # Query rewrite + semantic-drift verification
    │   ├── text_utils.py  # Shared tokenization and stopwords
    │   └── tools/         # Tool implementations and registry
    ├── eval/
    │   ├── frames_adapter.py
    │   └── tsv_adapter.py # TSV QA benchmark evaluation
    ├── api.py             # FastAPI REST API
    ├── cli.py             # Typer CLI
    └── ui.py              # Streamlit Web UI
```

## Quick Start

```bash
# Install (using uv)
uv sync

# Edit settings (at least one LLM API key)
cp .env.example .env
vi .env
```

### CLI

```bash
# Index documents (PDF, TXT, MD, directories, web pages)
uv run agentic-rag index ./my_docs
uv run agentic-rag index https://example.com/article

# Q&A
uv run agentic-rag query "What core concepts are mentioned in the documents?"

# Interactive chat
uv run agentic-rag chat

# Evaluate a TSV QA set
uv run agentic-rag eval-tsv ~/Downloads/agent_question.tsv --limit 10
```

### REST API

```bash
# Start the API server
uv run agentic-rag serve
```

API endpoints:

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/stats` | Vector store stats |
| `POST` | `/query` | Q&A `{"question": "..."}` |
| `POST` | `/index` | Index a source `{"source": "/path"}` |
| `POST` | `/index/file` | Upload and index a file |
| `DELETE` | `/reset` | Clear all data |

### Web UI

```bash
uv run streamlit run src/agentic_rag/ui.py
```

## Configuration

```env
# LLM Provider: openai | anthropic | ollama | opencode
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
OPENAI_API_KEY=sk-...

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

OPENCODE_API_KEY=oc_sk_...
OPENCODE_MODEL=big-pickle
OPENCODE_BASE_URL=https://opencode.ai/zen/go/v1

# Embedding (local uses sentence-transformers, no API key needed)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2

# --- Vector Store ---
# local: PersistentClient (single-machine)
# http:  HttpClient pointing at a central ChromaDB (multi-machine)
VECTOR_STORE_TYPE=local
CHROMA_PERSIST_DIR=./chroma_db
# CHROMA_HOST=chroma.example.com
# CHROMA_PORT=8000

# --- Agent Checkpoint ---
# memory:   MemorySaver (single-machine, in-memory state)
# postgres: PostgresSaver, shared PostgreSQL state (multi-machine)
CHECKPOINT_TYPE=memory
# POSTGRES_URI=postgresql://user:pass@host:5432/langgraph

# Server
API_HOST=0.0.0.0
API_PORT=8000
```

## ReAct Agent Workflow

```
Q: What is quantum computing?
                │
  [agent] ──── LLM thinks: "search the knowledge base first"
                │
  [tool]  ──── retrieve("quantum computing fundamentals")
                │ ← returns relevant document chunks
  [agent] ──── LLM analyzes: "enough info, summarize"
                │
  [tool]  ──── submit_answer("Quantum computing is ...")
                │
                END
```

The LLM picks a tool each turn:

| Tool | Purpose |
|------|---------|
| `retrieve` | Semantic search of the knowledge base (vector search) |
| `file_search` | Keyword search across files (ripgrep, exact terms/function names) |
| `web_search` | Search the web when local info is insufficient |
| `calculator` | Math evaluation |
| `submit_answer` | Submit the final answer and end the loop |

### Tuning the Graph Structure (GraphSpec)

Nodes, tools and step budgets are configuration, not hardcoded — A/B experiments need no code changes.

Switchable nodes: `planner`, `auto_decompose`, `agent`, `execute_tool`, `reflect`.
(`agent` and `execute_tool` form the ReAct core and cannot be disabled.)

```bash
# Show the effective configuration
agentic-rag graph --validate

# Temporarily disable a node/tool and regenerate the flow diagram
agentic-rag graph --disable-node reflect --disable-tool ask_user

# Load a profile from profiles/<name>.yaml
agentic-rag graph -p frames_local
```

Corresponding `.env` settings (profile loaded first, then these override):

```dotenv
agent_profile = frames_local        # profiles/frames_local.yaml
agent_disabled_nodes = reflect      # comma-separated
agent_disabled_tools = ask_user     # comma-separated
agent_rewrite_enabled = false       # skip rewrite, go straight to planner
agent_rewrite_verify = verify       # rewrite verification: off | heuristic | verify
```

`profiles/frames_local.yaml`:

```yaml
name: frames_local
disabled_tools: [web_search, ask_user]
rewrite_enabled: false
max_steps: 30
sub_agent_max_steps: 3
```

Programmatic usage:

```python
AgentGraph(spec=GraphSpec(disabled_nodes={"reflect"}, disabled_tools={"ask_user"}))
```

Notes:

- Disabled nodes still appear in the flow diagram but take a documented bypass at runtime (`reflect` disabled = accept any answer without verification; `planner` disabled = clear the plan and let the agent reason on its own). Routers and edges stay unchanged, so topology cannot be broken.
- When `ask_user` is disabled, `set_base_path` becomes non-interactive (no confirmation tool available), and the corresponding prompt rule is rewritten.
- Disabled tools are removed from the tool list, prompt rules, and execution path; a model that still calls one receives an explicit rejection.
- Typos or disabling required nodes raise an error listing the valid names.

### Rewrite Verification (drift detection)

`REWRITE_PROMPT` asks the model to "never change meaning, never invent facts, never drop time anchors", but a prompt cannot enforce this: a rewrite that turns `holders` into `hosted` or drops `as of August 1, 2024` silently corrupts every downstream retrieval while looking fine in the UI. So every rewrite is verified before use:

1. **Deterministic checks** (zero extra LLM calls) block: dropped time anchors, invented entities/numbers, dropped subject terms, known synonym swaps (`holder`→`hosted`, `mother`→`maiden name`), preamble/length blow-up, and turning a research question into a directory-switch request.
2. **LLM judge** runs only when deterministic checks fire, to arbitrate "real drift vs. false positive" (`trophy`→`championship` is a legitimate paraphrase that only a semantic comparison can rescue).
3. On drift, the model is asked to rewrite once more with the rejection reasons; if it still fails, the **original question is used** (always a valid query) and the reason is shown in the status bar.

```dotenv
agent_rewrite_verify = verify             # off | heuristic | verify
agent_rewrite_verify_retries = 1          # retries before falling back
```

| Mode | Behavior | Extra calls per query |
|------|----------|----------------------|
| `off` | No verification (legacy behavior) | 0 |
| `heuristic` | Deterministic checks + retry | 0–1 |
| `verify` | Checks + judge arbitration + retry | 0–2 |

Coverage thresholds (English 85%, Chinese 90%) are constants at the top of `rewrite.py`, not settings.

> To measure whether verification helps or hurts, run once with `agent_rewrite_verify=off` as a control. The only trade-off is that falling back to the original question yields worse retrieval keywords.

## Multi-Machine Deployment

The API service is stateless and can scale horizontally:

```
                    ┌──────────┐
                    │  LB      │  ← Load Balancer (nginx / ALB)
                    └────┬─────┘
              ┌──────────┼──────────┐
              ▼          ▼          ▼
        ┌─────────┐ ┌─────────┐ ┌─────────┐
        │ API     │ │ API     │ │ API     │  ← multiple uvicorn instances
        │ :8000   │ │ :8000   │ │ :8000   │
        └────┬────┘ └────┬────┘ └────┬────┘
              │          │          │
              ├──────────┼──────────┤
              ▼          ▼          ▼
        ┌──────────────────────────────────┐
        │  ChromaDB Server (standalone)     │  ← central vector database
        │  chroma run --path /data/chroma   │
        └──────────────────────────────────┘
              │
              ▼
        ┌──────────────────────────────────┐
        │  PostgreSQL                       │  ← shared agent state
        │  langgraph-checkpoint-postgres    │
        └──────────────────────────────────┘
```

### Enabling Multi-Machine Mode

```env
# .env
VECTOR_STORE_TYPE=http
CHROMA_HOST=your-chroma-host
CHROMA_PORT=8000

CHECKPOINT_TYPE=postgres
POSTGRES_URI=postgresql://user:pass@your-postgres:5432/langgraph

uv sync --group postgres
uv run agentic-rag serve
```

### Dependencies

```bash
# Single-machine (default)
uv sync

# Multi-machine (requires PostgreSQL checkpoint)
uv sync --group postgres
```

## Self-Refinement

After `submit_answer` is called, the answer goes through a **reflection** pass:

1. **Graph-level reflection**: the `reflect` node uses the LLM to evaluate answer quality (SUFFICIENT / INSUFFICIENT).
2. **Post-hoc reflection**: if the agent answered in plain text (without `submit_answer`), `query()` performs one more verification before returning.
3. **Retry loop**: rejected answers are cleared, a feedback system message is injected, and the agent re-searches and improves.

Enabled when `DSPY_ENABLED=false` (default), using the raw `LLMClient` for verification.

---

## DSPy Integration (Prompt Optimization)
