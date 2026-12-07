"""Extraction helpers for model responses.

Image-editing endpoints return images in one of three shapes depending on the
provider: a markdown image with a URL, a bare URL, or an inline base64 data URL.
All of them are normalised here so the rest of the pipeline only ever sees
bytes.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, Optional, Tuple

import requests

_DATA_URL_RE = re.compile(r"data:image/[^;]+;base64,([A-Za-z0-9+/=\s]+)")
_URL_RE = re.compile(r"https?://[^\s\)\]\"']+?\.(?:png|jpg|jpeg|webp)", re.I)
_MD_URL_RE = re.compile(r"!\[[^\]]*\]\((https?://[^\)]+)\)")


class ResponseFormatError(ValueError):
    """Raised when a response carries no image at all."""


def extract_text(content: Any) -> str:
    """Flatten the ``content`` field into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def parse_json_block(text: str) -> Dict[str, Any]:
    """Parse the first JSON object in ``text``, tolerating ``` fences."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"(\{.*\})", text, re.S)
        if brace:
            text = brace.group(1)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse JSON from model output: {text[:300]}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")
    return parsed


def find_image_reference(content: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return ``("b64" | "url", value)`` for the first image in ``content``."""
    if not isinstance(content, str):
        return None, None

    match = _DATA_URL_RE.search(content)
    if match:
        return "b64", re.sub(r"\s+", "", match.group(1))

    match = _MD_URL_RE.search(content)
    if match:
        return "url", match.group(1).strip()

    match = _URL_RE.search(content)
    if match:
        return "url", match.group(0).strip()

    return None, None


def fetch_image_bytes(content: Any, session: Optional[requests.Session] = None,
                      timeout: int = 120) -> bytes:
    """Resolve a model response into raw image bytes."""
    kind, value = find_image_reference(content)
    if kind is None:
        raise ResponseFormatError(
            f"No image found in the response: {str(content)[:300]}"
        )
    if kind == "b64":
        try:
            return base64.b64decode(value)
        except Exception as exc:  # pragma: no cover - malformed base64
            raise ResponseFormatError(f"Invalid base64 payload: {exc}") from exc

    http = session or requests
    response = http.get(value, timeout=timeout)  # type: ignore[attr-defined]
    response.raise_for_status()
    return response.content


__all__ = [
    "ResponseFormatError",
    "extract_text",
    "parse_json_block",
    "find_image_reference",
    "fetch_image_bytes",
]
