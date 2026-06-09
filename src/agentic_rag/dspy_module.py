from __future__ import annotations

from typing import Any

import dspy

from agentic_rag.config import settings


def build_lm(
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> dspy.LM:
    if settings.llm_provider == "ollama":
        model = f"ollama/{settings.ollama_model}"
        api_base = settings.ollama_base_url
    elif settings.llm_provider == "openai":
        model = settings.llm_model
        api_base = "https://api.openai.com/v1"
    else:
        raise ValueError(f"Unsupported LLM provider for DSPy: {settings.llm_provider}")

    return dspy.LM(
        model=model,
        api_base=api_base,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_reflect_lm() -> dspy.LM:
    return build_lm(temperature=0.0, max_tokens=200)


class DSPyAgentCaller:
    def __init__(self, lm: dspy.LM | None = None):
        self.lm = lm or build_lm()

    async def call(self, messages: list[dict], tools: list[dict[str, Any]]) -> dict:
        tool_descriptions = "\n".join(
            f"- {t['function']['name']}: {t['function']['description']}"
            for t in tools
        )

        system_msg = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"] if messages else ""

        prompt = (
            f"{system_msg}\n\n"
            f"## Available Tools\n{tool_descriptions}\n\n"
            f"## User Question\n{user_msg}"
        )

        history = []
        for m in messages[1:-1]:
            role = m["role"]
            content = m.get("content", "")
            tc = m.get("tool_calls")
            if tc:
                for t in tc:
                    args = t["function"]["arguments"]
                    history.append(
                        f"[Agent called {t['function']['name']}({args})]"
                    )
            elif role == "tool":
                history.append(f"[Tool result: {content[:200]}]")
            elif content:
                history.append(f"[{role}]: {content[:200]}")

        if history:
            prompt += "\n\n## Conversation History\n" + "\n".join(history[-10:])

        prompt += "\n\n## Your Next Action\nDecide what to do next: call a tool or submit_answer."

        response = self.lm(prompt, temperature=self.lm.kwargs.get("temperature", 0.3))

        raw = response[0] if isinstance(response, list) else str(response)

        return {
            "role": "assistant",
            "content": raw,
        }


class DSPyReflector:
    PROMPT = (
        "Does the agent's response answer the user's question?\n"
        "\n"
        "Question: {question}\n"
        "Agent: {answer}\n"
        "Evidence: {chunks}\n"
        "\n"
        "Reply SUFFICIENT or INSUFFICIENT:"
    )

    def __init__(self, lm: dspy.LM | None = None):
        self.lm = lm or build_reflect_lm()

    async def call(self, question: str, answer: str, chunks: str) -> tuple[bool, str]:
        prompt = self.PROMPT.format(
            question=question,
            answer=answer,
            chunks=chunks or "(none)",
        )

        for attempt in range(3):
            if attempt > 0:
                import asyncio
                await asyncio.sleep(0.1)

            response = self.lm(prompt, temperature=0.0)
            content = response[0] if isinstance(response, list) else str(response)
            content = (content or "").strip().upper()

            if not content:
                continue

            if "SUFFICIENT" in content:
                return True, ""

            for prefix in ["INSUFFICIENT:", "INSUFFICIENT"]:
                idx = content.find(prefix.upper())
                if idx >= 0:
                    feedback = content[idx + len(prefix):].strip()
                    if len(feedback) > 3:
                        return False, feedback
                    break

        return False, f"the answer did not fully address: {question}"


class DSPyCompilationPipeline:
    def __init__(self, lm: dspy.LM | None = None):
        self.lm = lm or build_lm()
        dspy.configure(lm=self.lm)

    def collect_training_data(
        self,
        log_file: str,
        output_file: str,
    ) -> list[dict]:
        import json

        examples = []
        with open(log_file) as f:
            for line in f:
                record = json.loads(line.strip())
                examples.append(record)

        with open(output_file, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        print(f"Collected {len(examples)} training examples → {output_file}")
        return examples

    def compile_reflect(
        self,
        trainset: list[dict],
        valset: list[dict] | None = None,
    ) -> str:
        reflect = DSPyReflector(self.lm)

        def metric(example, prediction, trace=None):
            return 1.0 if prediction.verdict == example.verdict else 0.0

        from dspy.teleprompt import BootstrapFewShot

        optimizer = BootstrapFewShot(metric=metric, max_bootstrapped_demos=4, max_labeled_demos=8)

        optimized = optimizer.compile(
            reflect,
            trainset=trainset,
            valset=valset,
        )

        return optimized

    def evaluate(
        self,
        testset: list[dict],
    ) -> dict:
        correct = 0
        total = len(testset)
        for ex in testset:
            is_sufficient, _ = reflect.call(ex["question"], ex["answer"], ex.get("chunks", ""))
            if is_sufficient == (ex.get("expected_verdict") == "SUFFICIENT"):
                correct += 1

        accuracy = correct / total if total > 0 else 0.0
        return {"accuracy": accuracy, "correct": correct, "total": total}
