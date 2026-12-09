from __future__ import annotations

import asyncio
import re

from agentic_rag.agent.prompts import PLANNER_PROMPT
from agentic_rag.agent.tools.response import tool_text
from agentic_rag.config import settings
from agentic_rag.models.schemas import AgentState
from agentic_rag.text_utils import MIN_WORD_LEN, STOPWORDS, word_tokens


class PlannerMixin:
    @staticmethod
    def _extract_keywords(text: str, limit: int = 12) -> list[str]:
        """Extract keyword phrases from a question for file discovery.

        Tokenises, strips possessives, drops pure stopwords and very short
        tokens, then builds adjacent bigrams (phrases like "first lady") AND
        unigrams. Bigrams are listed first because phrase searches are more
        specific and surface the right file (e.g. ``file_search "first lady"``
        ranks ``Harriet Lane.txt`` first). Consecutive duplicate tokens are
        collapsed so "first name ... first lady" does not emit "first first".

        Args:
            text: The (rewritten) question text.
            limit: Maximum number of keyword phrases to return.

        Returns:
            list[str]: Deduplicated keyword phrases.
        """
        filtered = [w for w in word_tokens(text) if w not in STOPWORDS and len(w) >= MIN_WORD_LEN]
        # 摺疊連續重複 token（避免 "first first" 這類垃圾 bigram）
        collapsed: list[str] = []
        for w in filtered:
            if not collapsed or collapsed[-1] != w:
                collapsed.append(w)
        content = collapsed
        bigrams = [" ".join(p) for p in zip(content, content[1:])]
        unigrams = list(content)
        # 片語優先，再補 unigram
        phrases = bigrams + unigrams
        seen: set[str] = set()
        result: list[str] = []
        for p in phrases:
            if p not in seen:
                seen.add(p)
                result.append(p)
        return result[:limit]

    async def _discover(self, state: AgentState) -> dict:
        """Deterministically surface candidate files relevant to the question.

        Runs ``file_search`` over keywords extracted from the question and
        aggregates the top-matching filenames into ``state.candidate_files``.
        This gives the (often weak) LLM a concrete menu of files to consult,
        instead of relying on it to recall which file holds the answer.

        Runs once; if ``candidate_files`` is already populated it is a no-op.
        Called from ``_plan`` rather than being its own node, so it costs no
        extra super-step on every agent turn.
        """
        if state.candidate_files:
            return {}
        # state.file_search_path 為 None 時，工具端會 fallback 到 settings 的預設路徑；
        # 這裡必須用同一個 fallback，否則 discover 會在 CLI chat（未傳 --path）時被跳過。
        search_path = state.file_search_path or settings.file_search_path
        if not search_path:
            return {}

        text = state.rewritten_question or state.question
        keywords = self._extract_keywords(text)
        # 瑣碎輸入（問候/確認/中文 meta 追問）抽不出關鍵字，無需探索檔案
        if not keywords:
            self._debug_log("discover", {"skipped": "no keywords"}, {})
            return {}

        if self.on_status:
            await self.on_status("Discovering relevant files...")

        self._debug_log("discover", {"keywords": keywords}, {})

        async def _search(kw: str) -> tuple[str, str]:
            try:
                return kw, tool_text(
                    await self.tools.execute("file_search", {"pattern": kw}, file_search_path=search_path)
                )
            except Exception as e:
                self._debug_log("discover", {"keyword": kw, "error": str(e)}, {})
                return kw, ""

        # file_search 會 fork 兩個 ripgrep 子行程；平行跑避免 12 個關鍵詞串行拖慢每輪
        outputs = await asyncio.gather(*(_search(kw) for kw in keywords))

        # 每個關鍵詞取前 3 名檔案，跨關鍵詞取聯集；以「命中多少個不同關鍵詞」
        # 排序（而非總命中數），避免超大型通用檔（如 President of the United
        # States.txt）淹沒真正相關的小檔（如 Harriet Lane.txt）。
        file_keywords: dict[str, set[str]] = {}
        for kw, output in outputs:
            hits_this_kw: list[str] = []
            for line in output.split("\n"):
                m = re.search(r"\((\d+)\s+matches\)\s*$", line)
                if not m:
                    continue
                fname = line[: m.start()].strip().lstrip("-").strip()
                if fname:
                    hits_this_kw.append(fname)
            for fname in hits_this_kw[:3]:
                file_keywords.setdefault(fname, set()).add(kw)

        ranked = sorted(file_keywords.items(), key=lambda x: (len(x[1]), len(x[0])), reverse=True)
        top = [f for f, _ in ranked[:10]]
        self._debug_log("discover", {"candidate_files": top}, {})
        if top and self.on_status:
            await self.on_status("Candidate files: " + ", ".join(top[:5]))
        return self._build_state_update(state, {"candidate_files": top})

    async def _plan(self, state: AgentState) -> dict:
        """Planner node: generate or regenerate a step-by-step plan.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with a new plan and plan_index=0.
        """
        if state.plan and state.plan_index < len(state.plan):
            return {}

        # 跳過無需規劃的瑣碎輸入（問候、確認如 "ok"、或針對前一則答案的中文
        # meta 追問）。planner/discover 都是針對本地英文文章做關鍵字檢索，
        # 這類輸入抽不出可檢索關鍵字，重新規劃只會產生雜訊。
        if self._is_trivial_input(state.rewritten_question or state.question):
            self._debug_log("plan", {"skipped": "trivial input"}, {})
            return self._build_state_update(
                state,
                {"plan": [], "plan_index": 0, "step_results": [], "current_step_worked": False, "last_plan_hash": ""},
            )

        if self.on_status:
            await self.on_status("Agent planning...")

        # Deterministic file discovery runs inline here rather than as its own
        # graph node: the planner executes only 1-3 times per question, whereas a
        # dedicated node would cost one super-step on *every* agent turn and eat
        # into LangGraph's recursion budget. Returns {} when already discovered.
        discovered = await self._discover(state)

        context = ""
        if state.plan:
            done = [f"✓ {s}" for i, s in enumerate(state.plan) if i < state.plan_index]
            if done:
                context = "\n\nCompleted so far:\n" + "\n".join(done)
            context += "\n\nThe previous plan was not sufficient. Create a better plan."

        prompt = self._apply_tool_policy(PLANNER_PROMPT.format(question=state.rewritten_question or state.question))
        # 讓 planner 知道 agent 已經在這個搜尋路徑上，避免把一般的「研究問題」誤判成
        # 路徑切換（否則會像續輪問研究問題卻又規劃一次 ask_user + set_base_path）。
        # 即使 file_search_path 此刻為 None（例如剛切換、尚未寫回），也依舊禁止把研究
        # 問題規劃成切換——切換只在「使用者明確要求」時才允許（見 PLANNER_PROMPT rule 7）。
        switch_tools = "ask_user/set_base_path" if self.spec.is_tool_enabled("ask_user") else "set_base_path"
        prompt += (
            f"\n\nNOTE: Do NOT plan a path-switch ({switch_tools}) for a normal "
            "research question or a follow-up. A directory switch is ONLY allowed when the "
            "user EXPLICITLY asks to change the directory. Treat the question above as a "
            "research task to be solved with file_search/read_file."
        )
        if state.file_search_path:
            prompt += (
                f" The current search path is already set to '{state.file_search_path}'; "
                f"you are ALREADY at this directory."
            )
        if state.candidate_files:
            prompt += (
                "\n\nCandidate files found by keyword search (prefer reading these over "
                "guessing filenames):\n" + "\n".join(f"  - {f}" for f in state.candidate_files)
            )
        prompt += context

        plan_span = self._current_trace.span("plan", input={"message": prompt}) if self._current_trace else None

        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            # reasoning 模型會先花大量 token 思考，512 常常還沒吐出清單就被截斷
            # 導致解析失敗，故放寬上限讓它有空間輸出最終的編號清單。
            max_tokens=2048,
        )
        steps = self._parse_plan(result.text)

        self._debug_log("plan", {}, {"result": result, "steps": steps})
        if self.on_status:
            if steps:
                await self.on_status("Plan:\n" + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(steps)))
            else:
                # Plan parsing failed — show raw output for debugging
                raw = result.text.strip()
                if raw:
                    await self.on_status("Plan (raw):\n" + raw[:500])

        if plan_span:
            plan_span.end(output={"plan": steps})

        # 任務錨定：task_question 是「使用者原始問題」，必須 sticky——一旦設定就絕不
        # 被追問/後續輪覆寫。只有首個實質性、非切換的 plan 會初始化它；之後無論 agent
        # 這輪規劃什麼（包含把追問「這是我問的問題嗎」規劃成 submit_answer），原始問題
        # 都保持不變，確保最終回答仍對齊使用者一開始問的問題。
        if self._is_switch_plan(steps):
            new_task = state.task_question
        elif not steps:
            new_task = state.task_question
        else:
            new_task = state.question if state.task_question is None else state.task_question

        update = {
            "plan": steps,
            "plan_index": 0,
            "task_question": new_task,
            "step_results": [],
            "current_step_worked": False,
            "last_plan_hash": "",
        }
        if discovered:
            update.update(discovered)
        return self._build_state_update(state, update)

    def _format_plan_section(self, plan: list[str], plan_index: int, step_results: list[str] | None = None) -> str:
        """Build the plan section string with dynamic markers for the system prompt.

        Args:
            plan: List of plan steps.
            plan_index: Current step index.
            step_results: Concise result captured for each completed step.

        Returns:
            str: Formatted plan section to inject into the system message.
        """
        if not plan:
            return ""
        lines: list[str] = []
        for i, step in enumerate(plan):
            if i < plan_index:
                marker = "✓"
            elif i == plan_index:
                marker = "→"
            else:
                marker = " "
            entry = f"[{marker}] {step}"
            if i < plan_index and i < len(step_results):
                result = step_results[i]
                if result:
                    entry += f"  → 結果: {result}"
            lines.append(entry)
        results_block = ""
        if step_results:
            capped = step_results[-6:]
            joined = "\n".join(f"- {r}" for r in capped)
            results_block = "\n\n## 已完成步驟的結果 (step results so far):\n" + joined
        return (
            "\n\n## Current Plan\n"
            + "\n".join(lines)
            + results_block
            + "\n\n## STRICT RULES (你是執行器 EXECUTOR):\n"
            + "1. 你是執行器：一次只處理「當前步驟」(marked →)，完成後才能前進。禁止預先做後面的步驟，也禁止重做已完成的步驟。\n"
            + "2. 每個步驟：先用 file_search 以該步驟指定的 EXACT 關鍵字檢索，再 read_file 抽出具體事實。\n"
            + '3. 每完成一個步驟，在你的 JSON 動作信封中把該步的 "done" 設為 true（純推理步用 "tool": null, "done": true）來推進到下一步；絕不能用純文字猜測就推進。回應必須是單一 JSON 物件（見 SYSTEM_PROMPT 的 Response format），不要再使用 [STEP_DONE] 文字標記。\n'
            + "4. 不要跳過步驟，也不要把多個步驟併成一步。\n"
            + "5. 不要讀取整份檔案 — 用 offset 和 max_lines 只讀相關行。\n"
            + "6. 當所有步驟都完成，呼叫 submit_answer 並整合所有步驟結果。\n"
            + "7. 傳給 submit_answer 的答案必須是針對「使用者原始問題」(task_question) 的「直接答案」(人名、日期、數字或短語)。絕不能把檔案摘要、傳記或多段報告當成答案；也絕不能回答一個「關於對話的 meta 問題」，要回答原始問題本身。\n"
            + "8. 必須走完 plan 的「每一個步驟」(包含最後一步 submit_answer 整合所有事實)，不得提早用一篇文章摘要結束。讀到文章後只抽取「該步驟要的具體事實」，不要把整篇內容摘要當成回答。\n"
            + "9. 若使用者的輸入是針對上一題答案的追問/澄清/質疑（例如「這是我問的問題嗎」「為什麼」「你怎麼分析的」），你的任務仍然是回答「原始問題」，不要把它當成新研究題目重跑，也不要把對話過程當成答案。\n"
            + "10. **最後一步一定呼叫 submit_answer，絕不把文章摘要當答案**：不管是否找齊所有事實，流程結束前都必須呼叫 submit_answer，給出對「原始問題」的直接答案。若某個事實在本地檔案找不到，且 web_search 可用，就先呼叫 web_search 補齊再 submit_answer；若 web_search 也找不到，就 submit_answer 並在答案中明說「根據提供的資料無法確認 X」。絕對禁止在沒有 submit_answer 的情況下，把讀到的文章摘要/報告當成最終回應。\n"
        )

    @staticmethod
    def _extract_sub_questions_from_plan(state: AgentState) -> list[str] | None:
        """If the plan requires decompose, extract sub-questions from the plan."""
        if not state.plan or state.plan_index >= len(state.plan):
            return None
        sub_questions = []
        for step in state.plan:
            m = re.match(r"[-*\d]*\.?\s*Sub-question\s+\d+\s*:\s*(.+)", step.strip())
            if not m:
                # Fallback: "Sub-question N:" anywhere in the line (planner sometimes
                # writes "Find the answer to X. Sub-question 1: ..." instead of
                # starting with the prefix).
                m = re.search(r"Sub-question\s+\d+\s*:\s*(.+)", step.strip())
            if not m:
                m = re.match(r"[-*\d]*\.?\s*Call\s+`decompose`\s+with\s+sub-question:\s*(.+)", step.strip())
            if m:
                text = m.group(1).strip().strip('"')
                if text:
                    sub_questions.append(text)
        return sub_questions if sub_questions else None
