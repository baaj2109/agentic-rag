from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw document loaded from a source file, web page, or directory."""

    id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = ""


class Chunk(BaseModel):
    """A text chunk produced by splitting a Document, with optional embedding."""

    id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    document_id: str = ""


class Query(BaseModel):
    """A vector store search request."""

    text: str
    top_k: int = 5
    filters: dict[str, Any] | None = None


class AgentState(BaseModel):
    """LangGraph ReAct 迴圈在任一時點的完整狀態。

    每個欄位都是「跨節點共享」的：planner 寫入 plan、agent 寫入 messages、
    execute_tool 寫入工具結果、reflect 讀取答案做驗證。LangGraph 會把各節點
    回傳的 dict 合併回這個物件，所以這裡的欄位同時扮演「節點之間的通訊協定」。

    分成五組：① 輸入與任務錨點 ② 對話與答案 ③ 迴圈控制 ④ 計畫進度
    ⑤ 環境權限與快取
    """

    # === ① 輸入與任務錨點 ===

    # 使用者這一輪問的原始問題（永遠保留原文，不被改寫覆蓋）。
    question: str

    # rewrite_question() 改寫後的版本，planner 與 agent 實際據以檢索的問題。
    # rewrite 關閉時（GraphSpec.rewrite_enabled=false）等於 question。
    rewritten_question: str = ""

    # 任務錨點：sticky，一旦設定就不再被後續輪覆寫。用途是防止追問被誤當成新任務，
    # 確保最後回答的對象仍是使用者一開始問的那件事。
    task_question: str | None = None

    # === ② 對話與答案 ===

    # 完整對話紀錄，OpenAI chat 格式的 dict list：assistant / user / tool。
    # 也是 plan 進度與 submit 判斷的依據（讀 messages[-1] 決定下一步路由）。
    messages: list[dict] = Field(default_factory=list)

    # 透過 retrieve（向量檢索）與 decompose 拿到的文件片段。
    # reflect 用它判斷「答案是否立基在檢索內容上」；為空時 reflect 會直接接受答案。
    retrieved_chunks: list[Chunk] = Field(default_factory=list)

    # 目前為止產生的候選答案。文字回答、submit_answer、auto_decompose 都會寫入，
    # 經 reflect 驗證通過後才會連同 finished=True 一起定案。
    answer: str = ""

    # 是否已完成（終止旗標）。為 True 時所有 router 都直接回 END。
    finished: bool = False

    # === ③ 迴圈控制 ===

    # 剩餘步數預算，這個迴圈真正的收束條件。每個 agent turn、每次工具執行、
    # 每次過早 submit 都會扣 1；扣到 0 時 agent 強制 best-effort 提交答案。
    # 必須與 LangGraph 的 recursion_limit 區隔開，否則會先撞上圖的上限（見 _recursion_limit）。
    remaining_steps: int = 30

    # 本次查詢的有效步數上限，用於進度顯示與 MAX_STEPS 計算；
    # 由 query() 的 max_steps 參數寫入，未設定時 fallback 到 spec.max_steps。
    max_steps: int = 40

    # reflect 驗證次數的累計。用於在連續被駁回時升級處理：2 次以上回到 planner
    # 重新規劃、達到 max_reflect_failures 則直接結束，避免無限 think-reflect 迴圈。
    reflect_failures: int = 0

    # 有答案但還沒被 reflect 驗證。_route 看到它會把流程送去 reflect 而不是 END。
    awaiting_verification: bool = False

    # 連續「計畫沒走完就 submit_answer」的次數。達到 max_premature_submits 後
    # 停止 nag，直接把答案交給 reflect，否則弱模型會卡在 submit ↔ 被念 的迴圈。
    consecutive_premature_submits: int = 0

    # 連續「沒有工具呼叫也沒有答案」的回合數；達到閾值時強制結束，避免 agent 空轉。
    consecutive_empty_turns: int = 0

    # === ④ 計畫進度 ===

    # planner 產生的步驟清單（字串陣列）。
    plan: list[str] = Field(default_factory=list)

    # 目前執行到第幾個計畫步驟。
    plan_index: int = 0

    # 每個計畫步驟各自的產出文字，索引對齊 plan。用途：判斷「模型聲稱完成但其實沒做」
    # ——需要工具的步驟若 step_results 仍是空字串，就擋下它的 submit_answer。
    step_results: list[str] = Field(default_factory=list)

    # 這一輪是否真的推進了目前那個計畫步驟（真的呼叫了對應工具）。
    # 用來防止模型把「搜尋」與「標記 done」拆成兩回合來假完成。
    current_step_worked: bool = False

    # auto_decompose 節點已執行幾次；用於限制重新 decompose 的次數（max_auto_decompose）。
    auto_decompose_count: int = 0

    # planner 產出的計畫雜湊。連續兩次產出完全相同的計畫就視為無效規劃，
    # 避免 planner 卡在「重新規劃同樣的東西」上。
    last_plan_hash: str = ""

    # === ⑤ 環境權限與快取 ===

    # 本次查詢是否允許上網。由 query() 逐輪傳入；benchmark（frames_adapter）
    # 固定傳 False 以確保只用本機檔案。
    allow_web_search: bool = True

    # 檔案類工具（file_search / read_file / list_files / tree）搜尋的根目錄。
    # None 表示沿用 settings.file_search_path；set_base_path 切換後會更新。
    file_search_path: str | None = None

    # 使用者（或 add_to_queue 工具）排入的後續任務。agent 每輪會取出最前面一項，
    # 以 "New task from queue: ..." 塞進訊息串，讓一次查詢能處理多件事。
    input_queue: list[str] = Field(default_factory=list)

    # 上一輪 assistant 的動作信封（stage / name / arguments / answer）。
    # submit_answer 的權威答案以 last_action["answer"] 為準（相容舊 tool 參數）。
    last_action: dict | None = None

    # 使用者已透過 ask_user 明確同意切換到的絕對路徑。
    # set_base_path 的安全柵欄：目標路徑必須等於此值才允許切換。
    path_confirmed_for: str | None = None

    # 因未取得同意而被拒絕的路徑，用於診斷與避免重複撞牆。
    blocked_base_path: str | None = None

    # _discover 依問題關鍵字用 file_search 撈出的候選檔名清單。
    # 給弱模型一份具體菜單，取代讓它憑記憶猜檔名。會寫進 planner prompt。
    candidate_files: list[str] = Field(default_factory=list)

    # 系統提示詞的雜湊。用來判斷本輪的 system message 是否需要重建，
    # 保持 prompt prefix 穩定以維持快取命中率。
    last_system_content_hash: str = ""
