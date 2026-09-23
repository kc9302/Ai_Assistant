"""Unit tests for the Claude provider. No network calls: ChatAnthropic is patched."""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.append(os.path.join(os.getcwd(), "backend"))

os.environ.setdefault("LLM_PROVIDER", "claude")
os.environ.setdefault("LLM_MODEL", "claude-opus-5")
os.environ.setdefault("LLM_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
os.environ.setdefault("EMBEDDING_PROVIDER", "huggingface")
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test")

from app.core.settings import settings  # noqa: E402
from app.llm.providers import get_provider  # noqa: E402
from app.llm.providers.claude import ClaudeProvider  # noqa: E402


class TestClaudeProvider(unittest.TestCase):
    def test_registry_resolves_claude(self):
        with patch.object(settings, "LLM_PROVIDER", "claude"):
            self.assertIsInstance(get_provider(), ClaudeProvider)
        with patch.object(settings, "LLM_PROVIDER", "anthropic"):
            self.assertIsInstance(get_provider(), ClaudeProvider)

    def test_local_only_kwargs_are_dropped(self):
        """get_llm() passes Ollama knobs and sampling params; ChatAnthropic must never see them."""
        with patch("langchain_anthropic.ChatAnthropic") as mock_chat, \
             patch.object(settings, "ANTHROPIC_API_KEY", "sk-ant-test"):
            provider = ClaudeProvider()
            provider.get_chat_model(
                model="claude-opus-5",
                keep_alive="5m",
                format="json",
                num_gpu=-1,
                num_ctx=8192,
                temperature=0.0,
                top_p=0.9,
            )
            mock_chat.assert_called_once()
            kwargs = mock_chat.call_args.kwargs
            for forbidden in ("format", "num_gpu", "num_ctx", "temperature", "top_p", "keep_alive"):
                self.assertNotIn(forbidden, kwargs)
            self.assertEqual(kwargs["model"], "claude-opus-5")
            self.assertEqual(kwargs["api_key"], "sk-ant-test")
            self.assertEqual(kwargs["max_tokens"], settings.LLM_MAX_TOKENS)

    def test_get_llm_integration_with_cache(self):
        """The generic get_llm() path works end-to-end with the Claude provider."""
        from app.agent.llm import _llm_cache, get_llm

        _llm_cache.clear()
        with patch("app.agent.llm.get_provider", return_value=ClaudeProvider()), \
             patch("langchain_anthropic.ChatAnthropic") as mock_chat:
            instance = MagicMock()
            instance.with_retry.return_value = instance
            mock_chat.return_value = instance

            llm1 = get_llm(model="claude-opus-5", format="json", is_complex=True)
            llm2 = get_llm(model="claude-opus-5", format="json", is_complex=True)

            self.assertIs(llm1, llm2)
            self.assertEqual(mock_chat.call_count, 1)
        _llm_cache.clear()

    def test_lifecycle_methods_are_noops(self):
        provider = ClaudeProvider()
        provider.prime(model="claude-opus-5")
        provider.unload()
        provider.ensure_embedding_model("x")

    def test_embeddings_use_huggingface_backend(self):
        with patch("app.llm.embeddings.get_huggingface_embeddings") as mock_hf, \
             patch.object(settings, "EMBEDDING_PROVIDER", "huggingface"):
            ClaudeProvider().get_embeddings(model="intfloat/multilingual-e5-small")
            mock_hf.assert_called_once_with("intfloat/multilingual-e5-small")

    def test_health_reports_auth_failure(self):
        import anthropic

        with patch("anthropic.Anthropic") as mock_client:
            err = anthropic.AuthenticationError(
                message="bad key", response=MagicMock(status_code=401), body=None
            )
            mock_client.return_value.models.retrieve.side_effect = err
            health = ClaudeProvider().health()
            self.assertFalse(health.ok)
            self.assertIn("auth", health.details)


if __name__ == "__main__":
    unittest.main()
