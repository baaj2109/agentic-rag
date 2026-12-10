# Agentic RAG

[English](README.en.md) | 中文

多供應商、多介面的 Agentic RAG 服務，使用 LLM-driven ReAct loop 實現真正的自主代理。

## 架構

```
使用者 → [CLI / API / Web UI]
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

**核心概念**：LLM 在每一步自主決定要「檢索知識庫」、「搜尋網路」、「計算數學」，還是「給出最終答案」，類似 AutoGPT 的思考-行動循環。

> 更完整的互動式架構圖（含 GraphSpec、多跳分解、狀態機等）請見 [docs/archify/](docs/archify/)。

## 評測結果（TSV Benchmark）

測試資料集：[google/frames-benchmark](https://huggingface.co/datasets/google/frames-benchmark)（824 題），匯出為 `~/Downloads/agent_question.tsv`，抽樣 50 題的結果：

| 指標 | 數值 |
|------|------|
| 使用模型 | OpenCode Go `mimo-v2.6-flash` |
| 平均準確率 | 62.0% |
| 平均延遲 | 227.7 s |
| 平均迭代數 | 8.0 |

> 評測命令：`uv run agentic-rag eval-tsv ~/Downloads/agent_question.tsv --limit 50`

## 互動式架構圖（Archify）

以 [Archify](https://github.com/) 產生的互動式圖集（支援 Light/Dark、縮放、搜尋、匯出），位於 `docs/archify/`：

- [總覽入口](docs/archify/index.html)
- [Chapter 1 — Agent 架構總覽（Components）](docs/archify/agent-architecture.html)
- [Chapter 2 — ReAct 執行流程（Workflow）](docs/archify/agent-workflow.html)
- [Chapter 3 — 多跳分解序列（Sequence）](docs/archify/agent-sequence.html)
- [Chapter 4 — 檔案發現與檢索資料流（Data Flow）](docs/archify/agent-dataflow.html)
- [Chapter 5 — AgentState 生命週期（Lifecycle）](docs/archify/agent-lifecycle.html)

## 專案結構

```
agentic_rag/
├── pyproject.toml
├── .env / .env.example
└── src/agentic_rag/
    ├── config.py          # Pydantic 設定（支援 .env）
    ├── models/schemas.py  # Document, Chunk, AgentState 等資料模型
    ├── ingestion/
    │   ├── loader.py      # 載入 PDF / TXT / MD / 網頁 / 目錄
    │   └── chunker.py     # 文字切割（可調 size/overlap）
    ├── storage/
    │   └── vector_store.py # ChromaDB 向量儲存
    ├── llm/
    │   └── client.py      # OpenAI / Anthropic / Ollama 抽象層
    ├── agent/
    │   ├── graph.py       # LangGraph ReAct loop（agent ↔ tool）
    │   ├── graph_spec.py  # GraphSpec：節點／工具／步數上限的宣告式設定
    │   ├── rewrite.py     # 問題改寫 + 語意漂移驗證（確定性檢查／LLM 裁判）
    │   ├── text_utils.py  # 共用分詞與停用詞
    │   └── tools/         # 工具實作與 registry
    ├── eval/
    │   ├── frames_adapter.py
    │   └── tsv_adapter.py # TSV 問答集評測
    ├── api.py             # FastAPI REST API
    ├── cli.py             # Typer 命令列介面
    └── ui.py              # Streamlit Web UI
```

## 快速開始

```bash
# 安裝（使用 uv）
uv sync

# 編輯設定（至少設一個 LLM 的 API key）
cp .env.example .env
vi .env
```

### CLI 命令列

```bash
# 索引文件（支援 PDF、TXT、MD、目錄、網頁）
uv run agentic-rag index ./my_docs
uv run agentic-rag index https://example.com/article

# 問答
uv run agentic-rag query "文件中有提到哪些核心概念？"

# 互動對話模式
uv run agentic-rag chat

# 評測 TSV 問答集
uv run agentic-rag eval-tsv ~/Downloads/agent_question.tsv --limit 10
```

### REST API

```bash
# 啟動 API 伺服器
uv run agentic-rag serve
```

API 端點：

| 方法 | 路徑 | 說明 |
|------|------|------|
| `GET` | `/health` | 健康檢查 |
| `GET` | `/stats` | 向量庫統計 |
| `POST` | `/query` | 問答 `{"question": "..."}` |
| `POST` | `/index` | 索引來源 `{"source": "/path"}` |
| `POST` | `/index/file` | 上傳檔案索引 |
| `DELETE` | `/reset` | 清除所有資料 |

### Web UI

```bash
uv run streamlit run src/agentic_rag/ui.py
```

## 設定

```env
# LLM Provider: openai | anthropic | ollama | opencode
LLM_PROVIDER=opencode
LLM_MODEL=gpt-4o
OPENAI_API_KEY=sk-...

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

OPENCODE_API_KEY=oc_sk_...
OPENCODE_MODEL=big-pickle
OPENCODE_BASE_URL=https://opencode.ai/zen/go/v1

# Embedding（local 使用本機 sentence-transformers，不需 API key）
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2

# --- Vector Store ---
# local: PersistentClient（單機測試用）
# http:   HttpClient，指向中央 ChromaDB 服務（多機器用）
VECTOR_STORE_TYPE=local
CHROMA_PERSIST_DIR=./chroma_db
# CHROMA_HOST=chroma.example.com
# CHROMA_PORT=8000

# --- Agent Checkpoint ---
# memory:   MemorySaver（單機，狀態在記憶體中）
# postgres: PostgresSaver，共享 PostgreSQL 儲存狀態（多機器用）
CHECKPOINT_TYPE=memory
# POSTGRES_URI=postgresql://user:pass@host:5432/langgraph

# Server
API_HOST=0.0.0.0
API_PORT=8000
```

## ReAct Agent 工作流程

```
問：量子計算是什麼？
                │
  [agent] ──── LLM 思考：「先查知識庫」
                │
  [tool]  ──── retrieve("量子計算 基本原理")
                │ ← 回傳相關文件片段
  [agent] ──── LLM 分析：「資訊夠了，總結回答」
                │
  [tool]  ──── final_answer("量子計算是一種...")
                │
                END
```

LLM 在每輪自主選擇工具：
| 工具 | 用途 |
|------|------|
| `retrieve` | 語意搜尋知識庫（向量檢索，概念比對） |
| `file_search` | 關鍵字搜尋檔案（ripgrep，條號/函式名/精確詞） |
| `web_search` | 搜尋網路（本地資訊不足時） |
| `calculator` | 數學計算 |
| `submit_answer` | 給出最終答案，結束循環 |

### 調整 Graph 結構（GraphSpec）

節點、工具與步數上限都是設定而非硬編碼，做 A/B 實驗不需要改程式碼。

目前可開關的節點：`planner`、`auto_decompose`、`agent`、`execute_tool`、`reflect`。
（`agent` 與 `execute_tool` 構成 ReAct 主迴圈，不允許停用。）

```bash
# 看目前生效的設定
agentic-rag graph --validate

# 臨時停用某個節點／工具，並重新產生流程圖
agentic-rag graph --disable-node reflect --disable-tool ask_user

# 用 profiles/<name>.yaml 描述一組實驗設定
agentic-rag graph -p frames_local
```

`.env` 對應的設定（`profiles/*.yaml` 會先載入，這裡的設定再疊加上去）：

```dotenv
agent_profile = frames_local        # profiles/frames_local.yaml
agent_disabled_nodes = reflect      # 逗號分隔
agent_disabled_tools = ask_user     # 逗號分隔
agent_rewrite_enabled = false       # 不改寫問題，直接進 planner
agent_rewrite_verify = verify       # 改寫驗證：off | heuristic | verify
```

`profiles/frames_local.yaml`：

```yaml
name: frames_local
disabled_tools: [web_search, ask_user]
rewrite_enabled: false
max_steps: 30
sub_agent_max_steps: 3
```

程式內也可以直接傳：

```python
AgentGraph(spec=GraphSpec(disabled_nodes={"reflect"}, disabled_tools={"ask_user"}))
```

行為說明：

- 停用的節點仍會出現在流程圖中，但執行時會走一條明確的 bypass（`reflect` 停用＝有答案就
  直接收、不再二次驗證；`planner` 停用＝清空計畫讓 agent 自己推理）。router 與邊不變，
  所以拓撲不會被改寫出錯。
- 停用 `ask_user` 時，`set_base_path` 改為非互動式直接切換（沒有確認工具就無法取得確認），
  對應的 prompt 規則也會改寫。
- 停用工具會同時從工具清單、prompt 規則與執行期被移除；模型若仍呼叫會收到明確拒絕。
- 名稱拼錯或停用必要節點會直接報錯並列出合法名稱。

### 改寫驗證（rewrite drift detection）

`REWRITE_PROMPT` 會要求模型「不得改變原意、不得捏造事實、不得丟掉時間錨點」，但 prompt
沒有強制力：一旦改寫把 `holders` 寫成 `hosted`、刪掉 `as of August 1, 2024`，錯誤會一路
靜靜傳到檢索階段，界面上看起來完全正常。因此改寫結果會在送出前被驗證：

1. **確定性檢查**（零額外 LLM 呼叫）擋下：時間錨點遺失、憑空出現的專有名詞／數字、
   問題主體詞被替換、已知同義詞對調（`holder`→`hosted`、`mother`→`maiden name`）、
   輸出前導語或長度暴增、以及把研究問題改寫成切目錄請求。
2. **LLM 裁判**只在確定性檢查報錯時才啟用，專門仲裁「是真漂移還是規則誤判」
   （`trophy`→`championship` 這種完全同義改寫只有語意比較分得出來）。
3. 被判定漂移時，帶著違規理由請模型重寫一次；仍不通過就**退回原問題**
   （原問題永遠是合法查詢），並在狀態列顯示原因。

```dotenv
agent_rewrite_verify = verify             # off | heuristic | verify
agent_rewrite_verify_retries = 1          # 帶原因重試幾次才退回
```

| 模式 | 行為 | 每次查詢的額外呼叫 |
| --- | --- | --- |
| `off` | 不驗證（等同舊行為） | 0 |
| `heuristic` | 只用確定性檢查＋重試 | 0～1 |
| `verify` | 確定性檢查＋裁判仲裁＋重試 | 0～2 |

覆蓋率門檻（英文 85%、中文 90%）在 `rewrite.py` 頂部常數，不做成設定項。

> 想知道驗證到底幫到還是反而掉分，用 `agent_rewrite_verify=off` 跑一次對照組。
> 因為退回原問題會讓檢索關鍵詞變差，這是這項功能唯一需要實測確認的取捨。

## 多機器部署

API 服務本身是 stateless 的，可水平擴展：

```
                    ┌──────────┐
                    │  LB      │  ← Load Balancer (nginx / ALB)
                    └────┬─────┘
              ┌──────────┼──────────┐
              ▼          ▼          ▼
        ┌─────────┐ ┌─────────┐ ┌─────────┐
        │ API     │ │ API     │ │ API     │  ← 多個 uvicorn 實例
        │ :8000   │ │ :8000   │ │ :8000   │
        └────┬────┘ └────┬────┘ └────┬────┘
              │          │          │
              ├──────────┼──────────┤
              ▼          ▼          ▼
        ┌──────────────────────────────────┐
        │  ChromaDB Server (standalone)     │  ← 中央向量資料庫
        │  chroma run --path /data/chroma   │
        └──────────────────────────────────┘
              │
              ▼
        ┌──────────────────────────────────┐
        │  PostgreSQL                       │  ← 共享 Agent 狀態
        │  langgraph-checkpoint-postgres    │
        └──────────────────────────────────┘
```

### 啟用多機器模式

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

### 依賴安裝

```bash
# 單機模式（預設）
uv sync

# 多機器模式（需 PostgreSQL checkpoint）
uv sync --group postgres
```

## Self-Refinement（自省機制）

Agent 在呼叫 `submit_answer` 後，會經過一層 **自省驗證**（Reflection）：

1. **Graph-level reflection**：`reflect` node 使用 LLM 評估答案品質（SUFFICIENT / INSUFFICIENT）
2. **Post-hoc reflection**：若 agent 用純文字回答（未呼叫 `submit_answer`），`query()` 會在結束前補做一次驗證
3. **Retry loop**：被拒絕的答案會清空，注入 feedback system message，讓 agent 重新搜尋後改進

啟動條件：`DSPY_ENABLED=false`（預設）時使用原始 LLMClient 進行驗證。

---

## DSPy Integration（Prompt 最佳化）

> Phase 1-4 逐步導入中

### 啟用 DSPy

```env
DSPY_ENABLED=true
```

啟用後，agent 的 LLM 呼叫和 reflection 皆透過 `dspy.LM` 進行，並可使用 DSPy 的 compiler 最佳化 prompts。

### 模組結構

```
src/agentic_rag/
└── dspy_module.py
    ├── build_lm()              → 建立 dspy.LM（支援 Ollama / OpenAI）
    ├── build_reflect_lm()      → 低溫度的 reflection LM
    ├── DSPyAgentCaller         → Agent 推理模組（取代 LLMClient.generate）
    ├── DSPyReflector           → Reflection 模組（附 retry 機制）
    └── DSPyCompilationPipeline → Prompt 最佳化管線
```

### Compilation Pipeline（Phase 4）

使用 `DSPyCompilationPipeline` 來最佳化 reflection 和 agent 的 prompts。

#### 步驟

**1. 收集訓練資料**

```bash
# 先執行多次 query，log 會自動記錄到檔案
uv run agentic-rag query "問題1"
uv run agentic-rag query "問題2"

# 轉換為 DSPy 訓練格式
uv run python3 -c "
from agentic_rag.dspy_module import DSPyCompilationPipeline
p = DSPyCompilationPipeline()
p.collect_training_data('./logs/queries.jsonl', './logs/trainset.jsonl')
"
```

**2. 執行 Compilation**

```python
from agentic_rag.dspy_module import DSPyCompilationPipeline
import json

p = DSPyCompilationPipeline()

# 載入訓練資料
trainset = []
with open("./logs/trainset.jsonl") as f:
    for line in f:
        trainset.append(json.loads(line))

# 最佳化 reflection 模組
optimized = p.compile_reflect(trainset)

# 儲存最佳化後的 prompts
optimized.save("./optimized/")
```

**3. 評估**

```bash
uv run python3 -c "
from agentic_rag.dspy_module import DSPyCompilationPipeline
p = DSPyCompilationPipeline()
metrics = p.evaluate(testset)
print(f'Accuracy: {metrics[\"accuracy\"]:.2%}')
"
```

**4. 切換到最佳化版本**

```python
# graph.py 內部使用方式
if settings.dspy_enabled:
    reflector = DSPyReflector()
    # 可載入預先 compile 好的 module
    reflector.load("./optimized/reflect_module.json")
    ok, feedback = await reflector.call(question, answer, chunks)
```

### 訓練資料格式

每筆記錄為 JSONL 格式：

```jsonl
{"question": "...", "answer": "...", "chunks": "...", "expected_verdict": "SUFFICIENT"}
{"question": "...", "answer": "...", "chunks": "...", "expected_verdict": "INSUFFICIENT", "expected_feedback": "..."}
```

建議蒐集至少 20-30 筆人工標註的資料後再跑 compilation。

---

## 技術棧

- **LangGraph** — ReAct loop 狀態機
- **ChromaDB** — 向量儲存
- **FastAPI** — REST API
- **Typer / Rich** — 命令列介面
- **Streamlit** — Web UI
- **sentence-transformers** — 本地 Embedding
- **OpenAI / Anthropic / Ollama** — 多供應商 LLM 支援
