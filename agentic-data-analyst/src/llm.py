"""LLM provider factory: Claude (default), Gemini, or a local Ollama model for testing."""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.guards import SpendTracker
from src.config import settings


def get_llm(provider: str | None = None, temperature: float | None = None):
    provider = (provider or settings.llm_provider).lower()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        model = settings.anthropic_model
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": settings.anthropic_api_key or None,
            "max_tokens": 4096,
        }
        if temperature is not None or not model.startswith("claude-sonnet-5-5"):
            kwargs["temperature"] = 0.0 if temperature is None else temperature
        return ChatAnthropic(**kwargs)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key or None,
            temperature=0.0 if temperature is None else temperature,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.0 if temperature is None else temperature,
        )
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use anthropic, gemini or ollama.")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def complete(
    llm,
    system: str,
    user: str,
    tracker: SpendTracker | None = None,
    config: dict | None = None,
) -> str:
    """One LLM call. Records token spend and raises SpendLimitExceeded past the cap."""
    if tracker is not None:
        tracker.check()
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)], config=config)
    usage = getattr(resp, "usage_metadata", None) or {}
    if tracker is not None:
        tracker.add(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
    return _text(resp.content)
