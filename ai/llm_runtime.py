from __future__ import annotations

"""Process-wide ChatOpenAI concurrency gate for MathBridge.

This module installs one shared semaphore around ChatOpenAI.invoke().
It is designed for Streamlit Community Cloud, where many browser sessions
share the same Python process.

Only LLM network calls are queued. Supabase, deterministic visuals, validators,
session-state logic, and SVG quality checks are not affected.
"""

import os
import threading
import time
from typing import Any

try:
    import streamlit as st
except Exception:  # pragma: no cover - keeps module usable outside Streamlit
    st = None

from langchain_openai import ChatOpenAI


DEFAULT_MAX_LLM_CONCURRENT = 5
DEFAULT_QUEUE_WAIT_SECONDS = 180.0

_STATE_LOCK = threading.Lock()
_COUNTER_LOCK = threading.Lock()
_SEMAPHORE: threading.BoundedSemaphore | None = None
_INSTALLED = False
_ACTIVE_CALLS = 0
_WAITING_CALLS = 0


def _setting(name: str, default: Any) -> Any:
    value = os.getenv(name)
    if value not in (None, ""):
        return value

    if st is not None:
        try:
            if name in st.secrets:
                return st.secrets.get(name)
        except Exception:
            pass

    return default


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(str(_setting(name, default)).strip())
    except Exception:
        value = default
    return max(1, value)


def _positive_float(name: str, default: float) -> float:
    try:
        value = float(str(_setting(name, default)).strip())
    except Exception:
        value = default
    return max(1.0, value)


def _queue_limit() -> int:
    return _positive_int(
        "MATHBRIDGE_MAX_LLM_CONCURRENT",
        DEFAULT_MAX_LLM_CONCURRENT,
    )


def _queue_wait_seconds() -> float:
    return _positive_float(
        "MATHBRIDGE_LLM_QUEUE_WAIT_SECONDS",
        DEFAULT_QUEUE_WAIT_SECONDS,
    )


def _get_semaphore() -> threading.BoundedSemaphore:
    global _SEMAPHORE

    if _SEMAPHORE is None:
        with _STATE_LOCK:
            if _SEMAPHORE is None:
                _SEMAPHORE = threading.BoundedSemaphore(_queue_limit())

    return _SEMAPHORE


def get_llm_queue_stats() -> dict[str, int]:
    """Small debug snapshot; safe to ignore in normal UI code."""
    with _COUNTER_LOCK:
        return {
            "active": int(_ACTIVE_CALLS),
            "waiting": int(_WAITING_CALLS),
            "limit": int(_queue_limit()),
        }


def install_global_llm_queue() -> None:
    """Install the queue once for every ChatOpenAI.invoke() in this process."""
    global _INSTALLED

    with _STATE_LOCK:
        if _INSTALLED:
            return

        # Also protect against module reloads: the class itself carries the
        # marker and original method reference.
        if getattr(ChatOpenAI, "_mathbridge_queue_installed", False):
            _INSTALLED = True
            return

        original_invoke = ChatOpenAI.invoke

        def queued_invoke(self: ChatOpenAI, *args: Any, **kwargs: Any) -> Any:
            global _ACTIVE_CALLS, _WAITING_CALLS

            semaphore = _get_semaphore()
            wait_seconds = _queue_wait_seconds()
            wait_started = time.perf_counter()

            with _COUNTER_LOCK:
                _WAITING_CALLS += 1

            acquired = False
            try:
                acquired = semaphore.acquire(timeout=wait_seconds)
            finally:
                with _COUNTER_LOCK:
                    _WAITING_CALLS = max(0, _WAITING_CALLS - 1)

            if not acquired:
                raise TimeoutError(
                    "MathBridge LLM queue wait exceeded "
                    f"{wait_seconds:.0f}s (max concurrent calls={_queue_limit()})."
                )

            with _COUNTER_LOCK:
                _ACTIVE_CALLS += 1

            try:
                waited = time.perf_counter() - wait_started
                if waited >= 1.0:
                    print(
                        "[LLM_QUEUE]",
                        {
                            "waited_seconds": round(waited, 3),
                            "limit": _queue_limit(),
                            "stats": get_llm_queue_stats(),
                        },
                        flush=True,
                    )

                return original_invoke(self, *args, **kwargs)
            finally:
                with _COUNTER_LOCK:
                    _ACTIVE_CALLS = max(0, _ACTIVE_CALLS - 1)
                semaphore.release()

        ChatOpenAI._mathbridge_original_invoke = original_invoke
        ChatOpenAI.invoke = queued_invoke
        ChatOpenAI._mathbridge_queue_installed = True
        _INSTALLED = True

        print(
            "[LLM_QUEUE] installed",
            {
                "max_concurrent": _queue_limit(),
                "queue_wait_seconds": _queue_wait_seconds(),
            },
            flush=True,
        )


__all__ = [
    "get_llm_queue_stats",
    "install_global_llm_queue",
]
