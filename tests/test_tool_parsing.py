import json
from agentic_rag.llm.client import LLMClient
from agentic_rag.config import settings

# Mock configuration for testing
settings.llm_provider = "ollama"
# settings.ollama_model = "gemma4:12b-mlx"
settings.ollama_model = "qwen3:14b"


def test_parse_json_tool_calls():
    client = LLMClient()
    settings.debug = True  # Enable debug logging

    # 模擬 Gemma 的 JSON 輸出
    raw_content = '我需要查一下檔案。 {"tool_call": {"name": "list_files", "arguments": {"directory": "api/apps"}}}'

    parsed_content, tool_calls = client._parse_raw_content(raw_content)

    assert parsed_content == "我需要查一下檔案。"
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "list_files"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"directory": "api/apps"}


def test_no_tool_calls():
    client = LLMClient()
    raw_content = "你好，請問有什麼我可以幫你的？"

    parsed_content, tool_calls = client._parse_raw_content(raw_content)

    assert parsed_content == raw_content
    assert tool_calls == []
