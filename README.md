# Agentic RAG

多供應商、多介面的 Agentic RAG 服務，使用 LLM-driven ReAct loop 實現真正的自主代理。

## 架構

```
使用者 → [CLI / API / Web UI]
                │
                ▼
       ┌──────────────────────┐
       │     ReAct Loop       │
       │                      │
       │  agent ──→ execute_tool
       │    ↑           │     │
       │    │           ▼     │
       │    └──── reflect ◄───┘
       │          │
       │     SUFFICIENT? ──→ END
       └──────────────────────┘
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
    │   └── tools.py       # 檢索、計算機、網頁搜尋、final_answer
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
# LLM Provider: openai | anthropic | ollama
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
OPENAI_API_KEY=sk-...

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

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
with open('./logs/trainset.jsonl') as f:
    for line in f:
        trainset.append(json.loads(line))

# 最佳化 reflection 模組
optimized = p.compile_reflect(trainset)

# 儲存最佳化後的 prompts
optimized.save('./optimized/')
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
    reflector.load('./optimized/reflect_module.json')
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
