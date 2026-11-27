"""Optional Langfuse tracing. Does nothing (no error) when keys are missing or the package is absent."""
from __future__ import annotations

import logging

from src.config import settings

log = logging.getLogger(__name__)
_handler = None
_tried = False


def get_callbacks() -> list:
    """LangChain callback list to pass in `config["callbacks"]`."""
    global _handler, _tried
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return []
    if not _tried:
        _tried = True
        try:
            try:  # Langfuse v3
                from langfuse import Langfuse
                from langfuse.langchain import CallbackHandler

                Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                _handler = CallbackHandler()
            except ImportError:  # Langfuse v2
                from langfuse.callback import CallbackHandler

                _handler = CallbackHandler(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
        except Exception as exc:  # tracing must never break the agent
            log.warning("Langfuse disabled: %s", exc)
            _handler = None
    return [_handler] if _handler else []
