from __future__ import annotations

import asyncio
import re
from pathlib import Path

from agentic_rag.agent.prompts import PLANNER_PROMPT
from agentic_rag.agent.tools.response import tool_text
from agentic_rag.config import settings
from agentic_rag.models.schemas import AgentState
from agentic_rag.text_utils import (
    SENTENCE_LEADERS,
    STOPWORDS,
    month_names,
    proper_nouns,
    word_tokens,
    years_and_numbers,
)

_QUOTED_PHRASE_RE = re.compile(r'"([^"]{2,80})"|“([^”]{2,80})”|\'([^\']{2,80})\'')
_PROPER_PHRASE_RE = re.compile(r"\b[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9'&.-]*(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9'&.-]*)+")
_NON_ENTITY_STARTERS = {
    "according",
    "assume",
    "consider",
    "given",
    "imagine",
    "let",
    "lets",
    "note",
    "picture",
    "say",
    "suppose",
    "think",
}
_ROMAN_NUMERAL_RE = re.compile(r"^[ivxlcdm]+$")


def _collect_content_hits(
    outputs: list[tuple[str, str]], weight_by_term: dict[str, float]
) -> tuple[dict[str, set[str]], dict[str, float]]:
    """從 file_search 輸出解析命中：每個關鍵詞取前 3 名檔案，累積 ``file_terms``/``file_weights``。

    每個關鍵詞取前 3 名檔案；內容命中與「檔名直接命中」合併計分。
    檔名命中很重要：FRAMES 題常用間接描述（例如 "the tapestry"），
    內容關鍵字抽不到，但檔名 Bayeux_Tapestry.html 能直接對上。

    Args:
        outputs: A list of tuples containing the keyword and the output from file_search.
        weight_by_term: A dictionary containing the weight for each keyword.

    Returns:
        A tuple containing the file terms and file weights.
    """
    file_terms: dict[str, set[str]] = {}
    file_weights: dict[str, float] = {}

    def _add_file_hit(filename: str, term: str, weight: float) -> None:
        file_terms.setdefault(filename, set()).add(term)
        file_weights[filename] = file_weights.get(filename, 0.0) + weight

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
            _add_file_hit(fname, kw, weight_by_term.get(kw, 1.0))
    return file_terms, file_weights


def _merge_filename_hits(
    filename_hits: dict[str, tuple[float, list[str]]], file_terms: dict[str, set[str]], file_weights: dict[str, float]
) -> None:
    """把「檔名直接命中」的加權分數與命中詞併入 ``file_terms``/``file_weights``。

    Args:
        filename_hits: A dictionary containing the filename hits.
        file_terms: A dictionary containing the file terms.
        file_weights: A dictionary containing the file weights.
    """
    for fname, (score, matched) in filename_hits.items():
        for term in matched:
            file_terms.setdefault(fname, set()).add(term)
        file_weights[fname] = file_weights.get(fname, 0.0) + score


def _rank_discovered_files(
    file_terms: dict[str, set[str]], file_weights: dict[str, float], limit: int = 10
) -> list[str]:
    """依加權分數排名取前 ``limit`` 個候選檔案。

    Weighted score is primary: a filename phrase hit (e.g. "Pope Paul II")
    is much stronger evidence than accumulating many generic unigram hits.

    Args:
        file_terms: A dictionary containing the file terms.
        file_weights: A dictionary containing the file weights.
        limit: The maximum number of files to return.

    Returns:
        A list of file paths.
    """
    ranked = sorted(
        file_terms.items(), key=lambda item: (file_weights.get(item[0], 0.0), len(item[1]), -len(item[0])), reverse=True
    )
    return [f for f, _ in ranked[:limit]]


class PlannerMixin:
    @staticmethod
    def _normalize_match_text(text: str) -> str:
        from agentic_rag.agent.discovery import normalize_match_text

        return normalize_match_text(text)

    @staticmethod
    def _extract_match_terms(text: str, limit: int = 80) -> list[tuple[str, float]]:
        """Extract weighted search/match terms from a question.

        Order matters: quoted phrases and proper nouns first (they identify the
        entities a FRAMES-style question is about), then unigrams, then bigrams.
        Unigrams before bigrams is deliberate — long questions otherwise spend the
        whole keyword budget on adjacent-word noise and never reach terms like
        ``tapestry`` or ``zirconium``.

        Args:
            text: Question text
            limit: Maximum number of terms to return

        Returns:
            List of (term, weight) tuples
        """
        terms: list[tuple[str, float]] = []
        seen: set[str] = set()

        def add(term: str, weight: float) -> None:
            cleaned = " ".join((term or "").lower().split())
            if len(cleaned) < 2 or cleaned in seen:
                return
            tokens = cleaned.split()
            if tokens and all(t in STOPWORDS for t in tokens):
                return
            if cleaned in _NON_ENTITY_STARTERS:
                return
            seen.add(cleaned)
            terms.append((cleaned, weight))

        for m in _QUOTED_PHRASE_RE.finditer(text or ""):
            add(next(g for g in m.groups() if g), 5.0)

        for m in _PROPER_PHRASE_RE.finditer(text or ""):
            phrase = re.sub(r"^(the|a|an)\s+", "", m.group(0).strip(), flags=re.IGNORECASE)
            add(phrase, 4.0)

        for term in proper_nouns(text or ""):
            # Roman numerals (II/III/IV...) are useful in names but far too
            # generic as filename/content signals (World War II, Paul II...).
            if term in _NON_ENTITY_STARTERS or (_ROMAN_NUMERAL_RE.fullmatch(term) and len(term) <= 3):
                continue
            add(term, 3.0)

        for num in years_and_numbers(text or ""):
            if len(num) >= 2:
                add(num, 3.0)
        for month in month_names(text or ""):
            add(month, 3.0)

        # Discover-specific floor is 3 (not the global MIN_WORD_LEN=4) so short
        # but decisive terms like "war", "art", "oil", "day" are not dropped.
        filtered = [
            w for w in word_tokens(text or "") if w not in STOPWORDS and w not in SENTENCE_LEADERS and len(w) >= 3
        ]
        collapsed: list[str] = []
        for w in filtered:
            if not collapsed or collapsed[-1] != w:
                collapsed.append(w)
        for w in collapsed:
            add(w, 1.0)
        for pair in zip(collapsed, collapsed[1:]):
            add(" ".join(pair), 2.0)

        return terms[:limit]

    @staticmethod
    def _extract_keywords(text: str, limit: int = 20) -> list[str]:
        """Extract keyword phrases from a question for file discovery.

        Tokenises, strips possessives, drops pure stopwords and very short
        tokens, then emits quoted/proper/number terms first, followed by
        unigrams and bigrams. Bigrams are still useful for phrases like
        ``first lady`` or ``dewey decimal``, but they no longer starve the
        unigram budget on long multi-hop questions.

        Args:
            text: Question text
            limit: Maximum number of keywords to return

        Returns:
            List of keyword phrases
        """
        return [term for term, _ in PlannerMixin._extract_match_terms(text, limit=limit * 3)][:limit]

    @staticmethod
    def _list_filenames(search_path: str, limit: int = 5000) -> list[str]:
        """List files under ``search_path`` as search-path-relative names.

        Args:
            search_path: Path to search
            limit: Maximum number of files to return

        Returns:
            List of filenames
        """
        root = Path(search_path).expanduser().resolve()
        if not root.is_dir():
            return []
        names: list[str] = []
        for path in root.rglob("*"):
            if not path.is_file() or path.name.startswith("."):
                continue
            names.append(path.relative_to(root).as_posix())
            if len(names) >= limit:
                break
        return sorted(names)

    @classmethod
    def _filename_matches(cls, filenames: list[str], text: str) -> dict[str, tuple[float, list[str]]]:
        """Score filenames by weighted term overlap with the question.

        Args:
            filenames: List of filenames
            text: Question text

        Returns:
            Dictionary of filename -> (score, matched_terms)
        """
        prepared: list[tuple[str, str, float, bool]] = []
        for term, weight in cls._extract_match_terms(text, limit=100):
            normalized = cls._normalize_match_text(term)
            if normalized:
                prepared.append((term, normalized, weight, " " in normalized))

        hits: dict[str, tuple[float, list[str]]] = {}
        for filename in filenames:
            stem = re.sub(r"\.[A-Za-z0-9]+$", "", filename)
            normalized = cls._normalize_match_text(stem)
            if not normalized:
                continue
            tokens = set(normalized.split())
            score = 0.0
            matched: list[str] = []
            for term, normalized_term, weight, is_phrase in prepared:
                if is_phrase:
                    if normalized_term in normalized:
                        score += weight * 3
                        matched.append(term)
                elif normalized_term in tokens:
                    score += weight
                    matched.append(term)
            if score:
                hits[filename] = (score, matched)
        return hits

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
        setup = self._discover_setup(state)  # 前置檢查：已發現過/無路徑/無關鍵字
        if setup is None:
            return {}
        search_path, text, keywords = setup

        if self.on_status:
            await self.on_status("Discovering relevant files...")

        terms = self._extract_match_terms(text, limit=120)
        weight_by_term = dict(terms)
        filenames = self._list_filenames(search_path)
        filename_hits = self._filename_matches(filenames, text) if filenames else {}

        self._debug_log("discover", {"keywords": keywords}, {})

        # file_search 會 fork 兩個 ripgrep 子行程；平行跑避免關鍵詞串行拖慢每輪
        outputs = await asyncio.gather(*(self._search_discover_keyword(search_path, kw) for kw in keywords))

        file_terms, file_weights = _collect_content_hits(outputs, weight_by_term)  # 內容命中計分
        _merge_filename_hits(filename_hits, file_terms, file_weights)  # 檔名命中計分
        top = _rank_discovered_files(file_terms, file_weights)  # 加權排名取前 10
        self._debug_log("discover", {"candidate_files": top}, {})
        if top and self.on_status:
            await self.on_status("Candidate files: " + ", ".join(top[:5]))
        return {"candidate_files": top}

    def _discover_setup(self, state: AgentState) -> tuple[str, str, list[str]] | None:
        """discover 前置檢查；不需執行時回傳 ``None``，否則回傳 ``(search_path, text, keywords)``。"""
        if state.candidate_files:
            return None
        # state.file_search_path 為 None 時，工具端會 fallback 到 settings 的預設路徑；
        # 這裡必須用同一個 fallback，否則 discover 會在 CLI chat（未傳 --path）時被跳過。
        search_path = state.file_search_path or settings.file_search_path
        if not search_path:
            return None

        text = state.rewritten_question or state.question
        keywords = self._extract_keywords(text)
        # 瑣碎輸入（問候/確認/中文 meta 追問）抽不出關鍵字，無需探索檔案
        if not keywords:
            self._debug_log("discover", {"skipped": "no keywords"}, {})
            return None
        return search_path, text, keywords

    async def _search_discover_keyword(self, search_path: str, kw: str) -> tuple[str, str]:
        """對單一關鍵詞執行 ``file_search``；失敗記錄 debug 並回傳空輸出不中斷。"""
        try:
            return kw, tool_text(await self.tools.execute("file_search", {"pattern": kw}, file_search_path=search_path))
        except Exception as e:
            self._debug_log("discover", {"keyword": kw, "error": str(e)}, {})
            return kw, ""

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
            return {"plan": [], "plan_index": 0, "step_results": [], "current_step_worked": False, "last_plan_hash": ""}

        if self.on_status:
            await self.on_status("Agent planning...")

        # Deterministic file discovery runs inline here rather than as its own
        # graph node: the planner executes only 1-3 times per question, whereas a
        # dedicated node would cost one super-step on *every* agent turn and eat
        # into LangGraph's recursion budget. Returns {} when already discovered.
        discovered = await self._discover(state)

        context = self._plan_context(state)  # 重規劃上下文（已完成步驟）
        prompt = self._build_plan_prompt(state, context)  # 組合 planner prompt

        plan_span = self._current_trace.span("plan", input={"message": prompt}) if self._current_trace else None

        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            # reasoning 模型會先花大量 token 思考，512 常常還沒吐出清單就被截斷
            # 導致解析失敗，故放寬上限讓它有空間輸出最終的編號清單。
            max_tokens=2048,
        )
        steps = self._parse_plan(result.text)

        await self._report_plan(result, steps, plan_span)  # 除錯/狀態/span 收尾
        new_task = self._resolve_task_question(state, steps)  # 任務錨定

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
        return update

    def _plan_context(self, state: AgentState) -> str:
        """組裝重規劃上下文：已完成步驟清單 + 「前一版計畫不夠」提示。"""
        context = ""
        if state.plan:
            done = [f"✓ {s}" for i, s in enumerate(state.plan) if i < state.plan_index]
            if done:
                context = "\n\nCompleted so far:\n" + "\n".join(done)
            context += "\n\nThe previous plan was not sufficient. Create a better plan."
        return context

    def _build_plan_prompt(self, state: AgentState, context: str) -> str:
        """組合 planner prompt：工具政策 + 禁止路徑切換 NOTE + 目前路徑 + 候選檔案 + 重規劃上下文。"""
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
        return prompt

    async def _report_plan(self, result, steps: list[str], plan_span) -> None:
        """planner 收尾：debug 記錄 → 狀態顯示 plan（解析失敗時顯示 raw）→ 結束 span。"""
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

    def _resolve_task_question(self, state: AgentState, steps: list[str]) -> str | None:
        """任務錨定：``task_question`` 是「使用者原始問題」，必須 sticky——一旦設定就絕不
        被追問/後續輪覆寫。只有首個實質性、非切換的 plan 會初始化它；之後無論 agent
        這輪規劃什麼（包含把追問「這是我問的問題嗎」規劃成 submit_answer），原始問題
        都保持不變，確保最終回答仍對齊使用者一開始問的問題。
        """
        if self._is_switch_plan(steps):
            return state.task_question
        if not steps:
            return state.task_question
        return state.question if state.task_question is None else state.task_question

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
