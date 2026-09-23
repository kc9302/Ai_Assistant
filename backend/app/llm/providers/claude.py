"""Claude (Anthropic API) provider.

Uses ``langchain-anthropic``, which wraps the official ``anthropic`` SDK, so the
rest of the agent keeps talking to a ``BaseChatModel`` exactly as it does with
Ollama or LM Studio.

Differences from the local providers that this class absorbs:

* No local model lifecycle: ``keep_alive``, ``prime`` and ``unload`` are no-ops.
* Ollama-only tuning knobs (``num_gpu``, ``num_ctx``, ``format`` ...) are dropped.
* Claude 4.6+ models reject ``temperature``/``top_p``/``top_k`` when thinking is
  on, so sampling parameters are never forwarded. Router/planner/executor use
  native structured output (see ``app.agent.structured``).
* Anthropic has no embeddings endpoint, so embeddings come from
  ``app.llm.embeddings`` (HuggingFace local model by default).
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.embeddings import Embeddings

from app.core.settings import settings
from app.llm.embeddings import get_embeddings_backend
from app.llm.providers.base import LLMProvider, ProviderHealth

logger = logging.getLogger(__name__)

# Keys that only make sense for local runtimes and would break ChatAnthropic.
_LOCAL_ONLY_KWARGS = {
    "format",
    "ollama_kwargs",
    "options",
    "keep_alive",
    "num_gpu",
    "num_ctx",
    "num_thread",
    "num_batch",
    "repeat_last_n",
    "repeat_penalty",
    # Sampling params are rejected by Claude Opus 5 / Sonnet 5 / Fable 5 family.
    "temperature",
    "top_k",
    "top_p",
}

DEFAULT_CLAUDE_MODEL = "claude-opus-5"


class ClaudeProvider(LLMProvider):
    name = "claude"
    supports_structured_output = True

    def __init__(self) -> None:
        self._api_key = settings.ANTHROPIC_API_KEY or settings.LLM_API_KEY
        self._base_url = settings.LLM_BASE_URL or None

    @staticmethod
    def _filter_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
        dropped = sorted(k for k in kwargs if k in _LOCAL_ONLY_KWARGS)
        if dropped:
            logger.debug("ClaudeProvider ignoring local-only kwargs: %s", dropped)
        return {k: v for k, v in kwargs.items() if k not in _LOCAL_ONLY_KWARGS}

    def get_chat_model(
        self,
        *,
        model: str,
        keep_alive: str | None = None,
        **kwargs: Any,
    ):
        _ = keep_alive
        from langchain_anthropic import ChatAnthropic

        clean_kwargs = self._filter_kwargs(kwargs)
        client_kwargs: dict[str, Any] = {
            "model": model or DEFAULT_CLAUDE_MODEL,
            "max_tokens": clean_kwargs.pop("max_tokens", settings.LLM_MAX_TOKENS),
            "timeout": clean_kwargs.pop("timeout", settings.LLM_TIMEOUT_SECONDS),
            "max_retries": clean_kwargs.pop("max_retries", 2),
        }
        if self._api_key:
            client_kwargs["api_key"] = self._api_key  # else SDK reads ANTHROPIC_API_KEY
        if self._base_url:
            client_kwargs["base_url"] = self._base_url
        client_kwargs.update(clean_kwargs)
        return ChatAnthropic(**client_kwargs)

    def get_embeddings(self, *, model: str) -> Embeddings:
        return get_embeddings_backend(model)

    def ensure_embedding_model(self, model: str) -> None:
        # HuggingFace models download on first use; nothing to pull up front.
        _ = model

    def prime(self, *, model: str, keep_alive: str | None = None) -> None:
        # Hosted model: nothing to warm up, and a probe request would cost money.
        _ = (model, keep_alive)

    def unload(self, *, model: str | None = None) -> None:
        _ = model

    def health(self) -> ProviderHealth:
        """Cheap liveness check via the Models API (no tokens billed)."""
        try:
            import anthropic
        except ImportError as exc:
            return ProviderHealth(ok=False, base_url=self._base_url, details=f"anthropic SDK missing: {exc}")

        try:
            client = anthropic.Anthropic(
                api_key=self._api_key, base_url=self._base_url, timeout=5.0
            )
            client.models.retrieve(settings.LLM_MODEL or DEFAULT_CLAUDE_MODEL)
            return ProviderHealth(ok=True, base_url=self._base_url or "https://api.anthropic.com")
        except anthropic.AuthenticationError as exc:
            return ProviderHealth(ok=False, base_url=self._base_url, details=f"auth: {exc}")
        except anthropic.NotFoundError as exc:
            return ProviderHealth(ok=False, base_url=self._base_url, details=f"model: {exc}")
        except Exception as exc:  # network, rate limit, etc.
            return ProviderHealth(ok=False, base_url=self._base_url, details=str(exc))
