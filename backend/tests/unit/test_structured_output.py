"""Unit tests for app.agent.structured (provider-aware structured output). No network."""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.append(os.path.join(os.getcwd(), "backend"))

os.environ.setdefault("LLM_PROVIDER", "ollama")
os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434")
os.environ.setdefault("LLM_MODEL", "gpt-oss:20b")
os.environ.setdefault("LLM_EMBEDDING_MODEL", "nomic-embed-text")

from langchain_core.messages import HumanMessage  # noqa: E402

from app.agent.schemas import RouterResponse  # noqa: E402
from app.agent.structured import StructuredOutputError, invoke_structured  # noqa: E402


class _Resp:
    def __init__(self, content):
        self.content = content


class _LLM:
    """Minimal stand-in for a chat model: fixed reply, optional with_fallbacks."""

    def __init__(self, content):
        self.content = content
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        return _Resp(self.content)

    def with_fallbacks(self, _fallbacks):
        return self


class TestJsonModePath(unittest.TestCase):
    """Ollama / LM Studio: manual JSON parsing."""

    def setUp(self):
        patcher = patch("app.agent.structured.get_provider")
        self.mock_provider = patcher.start()
        self.mock_provider.return_value.supports_structured_output = False
        self.addCleanup(patcher.stop)

    def test_parses_fenced_json(self):
        llm = _LLM('Sure!\n```json\n{"mode": "simple", "reasoning": "calendar"}\n```')
        result = invoke_structured(
            RouterResponse, [HumanMessage(content="hi")], llm_factory=lambda **_: llm, model="m"
        )
        self.assertIsInstance(result, RouterResponse)
        self.assertEqual(result.mode, "simple")

    def test_repairs_malformed_json_via_llm(self):
        broken = _LLM('{"mode": "complex", "reasoning": ')  # truncated
        fixed = _LLM('{"mode": "complex", "reasoning": "repaired"}')
        seen = []

        def factory(**kwargs):
            seen.append(kwargs)
            # fix_json_with_llm always asks with is_complex=True and format="json"
            return fixed if len(seen) > 2 else broken

        result = invoke_structured(RouterResponse, [HumanMessage(content="x")], llm_factory=factory, model="m")
        self.assertEqual(result.reasoning, "repaired")

    def test_empty_then_still_empty_raises(self):
        llm = _LLM("")
        with self.assertRaises(StructuredOutputError):
            invoke_structured(RouterResponse, [HumanMessage(content="x")], llm_factory=lambda **_: llm, model="m")

    def test_factory_receives_json_format_flag(self):
        seen = []

        def factory(**kwargs):
            seen.append(kwargs)
            return _LLM('{"mode": "answer", "reasoning": "r"}')

        invoke_structured(RouterResponse, [HumanMessage(content="x")], llm_factory=factory, model="m", is_complex=True)
        self.assertEqual(seen[0], {"model": "m", "format": "json", "is_complex": True})
        self.assertEqual(seen[1], {"model": "m", "format": "", "is_complex": True})


class TestNativePath(unittest.TestCase):
    """Claude: with_structured_output returns a validated object directly."""

    def setUp(self):
        patcher = patch("app.agent.structured.get_provider")
        self.mock_provider = patcher.start()
        self.mock_provider.return_value.supports_structured_output = True
        self.addCleanup(patcher.stop)

    def test_uses_with_structured_output(self):
        llm = MagicMock()
        llm.with_structured_output.return_value.invoke.return_value = RouterResponse(mode="complex", reasoning="n")
        factory = MagicMock(return_value=llm)

        result = invoke_structured(RouterResponse, [HumanMessage(content="x")], llm_factory=factory, model="claude-opus-5")

        self.assertEqual(result.mode, "complex")
        llm.with_structured_output.assert_called_once_with(RouterResponse, include_raw=False)
        # Native path never asks for JSON mode and calls the factory exactly once.
        factory.assert_called_once_with(model="claude-opus-5", format="", is_complex=False)

    def test_dict_result_is_validated(self):
        llm = MagicMock()
        llm.with_structured_output.return_value.invoke.return_value = {"mode": "answer", "reasoning": "d"}
        result = invoke_structured(RouterResponse, [HumanMessage(content="x")], llm_factory=lambda **_: llm, model="m")
        self.assertIsInstance(result, RouterResponse)


if __name__ == "__main__":
    unittest.main()
