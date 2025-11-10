"""Utilities for interacting with a local gpt-oss server."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, Optional

import requests

DEFAULT_API_BASE = "http://localhost:1234/v1"


def resolve_api_base(explicit: Optional[str] = None) -> str:
    """Return the API base for a gpt-oss deployment.

    Preference order:
        1. Explicit argument
        2. ``GPT_OSS_API_BASE`` environment variable
        3. ``OPENINTERPRETER_GPT_OSS_API_BASE`` environment variable
        4. ``DEFAULT_API_BASE`` constant
    """

    if explicit:
        return explicit

    return (
        os.getenv("GPT_OSS_API_BASE")
        or os.getenv("OPENINTERPRETER_GPT_OSS_API_BASE")
        or DEFAULT_API_BASE
    )


def resolve_api_key(explicit: Optional[str] = None) -> Optional[str]:
    """Return the API key for a gpt-oss deployment, if any."""

    if explicit:
        return explicit

    return os.getenv("GPT_OSS_API_KEY") or os.getenv("OPENINTERPRETER_GPT_OSS_API_KEY")


def _ensure_chat_completions_path(api_base: str) -> str:
    api_base = api_base.rstrip("/")
    if api_base.endswith("/chat/completions"):
        return api_base
    return f"{api_base}/chat/completions"


def stream_chat_completions(
    *,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: tuple[int, int] = (10, 120),
    stream: bool = True,
    **payload: Any,
) -> Iterator[Dict[str, Any]]:
    """Stream chat completions from a local gpt-oss server.

    Parameters mirror OpenAI's Chat Completions API. The function yields raw
    JSON payloads for each streamed chunk so callers can adapt the structure to
    their needs.
    """

    resolved_api_base = resolve_api_base(api_base)
    if not resolved_api_base:
        raise RuntimeError(
            "No API base configured for gpt-oss. Set `GPT_OSS_API_BASE` or "
            "`OPENINTERPRETER_GPT_OSS_API_BASE`, or pass `api_base`."
        )

    resolved_api_key = resolve_api_key(api_key)

    url = _ensure_chat_completions_path(resolved_api_base)
    headers = {"Content-Type": "application/json"}
    if resolved_api_key:
        headers["Authorization"] = f"Bearer {resolved_api_key}"

    request_payload: Dict[str, Any] = dict(payload)
    request_payload.setdefault("stream", stream)

    try:
        response = requests.post(
            url,
            headers=headers,
            json=request_payload,
            stream=request_payload["stream"],
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:  # pragma: no cover - network
        raise RuntimeError(
            "Unable to connect to the local gpt-oss server. Ensure it is running "
            "and that the configured API base points to it."
        ) from exc

    try:
        if not request_payload["stream"]:
            yield response.json()
            return

        content_type = response.headers.get("content-type", "")
        if "text/event-stream" not in content_type:
            yield response.json()
            return

        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue

            if line.startswith("data:"):
                line = line.split("data:", 1)[1].strip()

            if not line or line == "[DONE]":
                if line == "[DONE]":
                    break
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
    finally:
        response.close()
