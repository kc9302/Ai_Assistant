"""Provider-aware structured output.

Hosted models (Claude) return schema-valid objects natively through tool use,
so ``with_structured_output`` is reliable there. Local OSS models served by
Ollama / LM Studio often break JSON mode, so for them we keep the defensive
path: JSON-mode call with plain-text fallback, ``extract_json`` clean-up,
Pydantic parse, and a last-resort "fix this JSON" LLM call.

Callers pass ``llm_factory`` (normally ``app.agent.graph.get_llm``) so that the
existing tests, which patch ``app.agent.graph.get_llm``, keep working.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Sequence, Type, TypeVar

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from app.core.utils import extract_json
from app.llm.providers import get_provider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when the model response could not be turned into ``schema``."""


def provider_supports_native_structured_output() -> bool:
    return bool(getattr(get_provider(), "supports_structured_output", False))


def invoke_structured(
    schema: Type[T],
    messages: Sequence[Any],
    *,
    llm_factory: Callable[..., Any],
    model: str,
    is_complex: bool = False,
) -> T:
    """Run ``messages`` through ``model`` and return a validated ``schema`` instance."""
    if provider_supports_native_structured_output():
        return _invoke_native(schema, messages, llm_factory=llm_factory, model=model, is_complex=is_complex)
    return _invoke_json_mode(schema, messages, llm_factory=llm_factory, model=model, is_complex=is_complex)


# --------------------------------------------------------------------------- #
# Native path (Claude): tool-use based structured output
# --------------------------------------------------------------------------- #
def _invoke_native(schema, messages, *, llm_factory, model, is_complex) -> T:
    llm = llm_factory(model=model, format="", is_complex=is_complex)
    structured = llm.with_structured_output(schema, include_raw=False)
    result = structured.invoke(list(messages))
    if isinstance(result, schema):
        return result
    if isinstance(result, dict):
        return schema.model_validate(result)
    raise StructuredOutputError(f"Unexpected structured output type: {type(result).__name__}")


# --------------------------------------------------------------------------- #
# JSON-mode path (Ollama / LM Studio): defensive manual parsing
# --------------------------------------------------------------------------- #
def _invoke_json_mode(schema, messages, *, llm_factory, model, is_complex) -> T:
    parser = PydanticOutputParser(pydantic_object=schema)

    primary = llm_factory(model=model, format="json", is_complex=is_complex)
    fallback = llm_factory(model=model, format="", is_complex=is_complex)
    # Test doubles may not implement with_fallbacks; degrade to the primary.
    chain = primary.with_fallbacks([fallback]) if hasattr(primary, "with_fallbacks") else primary

    response = chain.invoke(list(messages))
    content = getattr(response, "content", response) or ""
    if not str(content).strip():
        logger.warning("JSON-mode model returned empty content. Retrying with plain mode...")
        response = fallback.invoke(list(messages))
        content = getattr(response, "content", response) or ""

    json_str = extract_json(str(content)) or str(content)
    if not json_str.strip():
        raise StructuredOutputError("Model returned empty content")

    try:
        return parser.parse(json_str)
    except Exception as parse_err:
        logger.warning("JSON parse failed for %s: %s. Attempting LLM fix...", schema.__name__, parse_err)
        return fix_json_with_llm(json_str, str(parse_err), parser, llm_factory=llm_factory, model=model)


def fix_json_with_llm(json_str: str, error: str, parser: PydanticOutputParser, *, llm_factory, model) -> T:
    """Ask the model to repair malformed JSON. Raises StructuredOutputError on failure."""
    llm = llm_factory(model=model, format="json", is_complex=True)
    prompt = f"""The following text was expected to be a valid JSON but parsing failed.
Error: {error}
Raw Text:
{json_str}

Please extract and fix the JSON. Respond ONLY with the fixed JSON object.
"""
    try:
        response = llm.invoke(prompt)
        fixed = extract_json(getattr(response, "content", str(response)))
        return parser.parse(fixed)
    except Exception as exc:
        logger.error("JSON fixing failed: %s", exc)
        raise StructuredOutputError(str(exc)) from exc
