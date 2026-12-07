"""A small, dependency-light HTTP client for the OpenAI-style endpoints.

Both the editing model and the VLM judge are reached through a
``/chat/completions`` route with the same request shape, so one client covers
both. The client adds what the raw scripts lacked:

* exponential back-off on 429/5xx and on transport errors;
* per-thread sessions (so it is safe to use from a thread pool);
* timing information returned alongside the payload, for the cost table;
* a single place where the API key is read, so keys never appear in configs.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class APIError(RuntimeError):
    """Raised when an endpoint keeps failing after every retry."""

    def __init__(self, message: str, status: Optional[int] = None,
                 body: Optional[str] = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass
class ChatResult:
    """Payload of one successful call plus where the wall-clock time went."""

    data: Dict[str, Any]
    latency_s: float
    status: int = 200
    usage: Dict[str, Any] = field(default_factory=dict)

    @property
    def content(self) -> Any:
        try:
            return self.data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover
            raise APIError(f"Unexpected response shape: {str(self.data)[:300]}") from exc


class ChatClient:
    """Thread-safe, retrying client for ``/chat/completions`` endpoints."""

    def __init__(
        self,
        url: str,
        api_key: str,
        timeout: int = 300,
        max_retries: int = 3,
        verify_tls: bool = True,
        proxy: Optional[str] = None,
        backoff: float = 2.0,
    ) -> None:
        self.url = url
        self._api_key = api_key
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.verify_tls = verify_tls
        self.proxy = proxy
        self.backoff = backoff
        self._local = threading.local()

    # -- session -----------------------------------------------------------
    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.trust_env = False  # do not inherit system proxies by accident
            session.verify = self.verify_tls
            if self.proxy:
                session.proxies.update({"http": self.proxy, "https": self.proxy})
            session.headers.update({
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            })
            self._local.session = session
        return session

    # -- request -----------------------------------------------------------
    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> ChatResult:
        payload: Dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if extra:
            payload.update(extra)

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = self._session().post(
                    self.url, json=payload, timeout=self.timeout
                )
            except requests.exceptions.RequestException as exc:
                last_error = exc
                self._sleep(attempt)
                continue

            elapsed = time.perf_counter() - started
            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise APIError(f"Response is not JSON: {response.text[:300]}") from exc
                return ChatResult(
                    data=data,
                    latency_s=elapsed,
                    status=response.status_code,
                    usage=data.get("usage", {}) or {},
                )

            body = response.text[:500]
            if response.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                last_error = APIError(
                    f"HTTP {response.status_code} (attempt {attempt})", 
                    status=response.status_code, body=body,
                )
                self._sleep(attempt)
                continue
            raise APIError(
                f"HTTP {response.status_code} from {self.url}: {body}",
                status=response.status_code, body=body,
            )

        raise APIError(f"Giving up after {self.max_retries} attempts: {last_error}")

    def _sleep(self, attempt: int) -> None:
        time.sleep(min(self.backoff * attempt, 30.0))


def build_client(
    base_url: str,
    api_key: str,
    chat_completions_url: Optional[str] = None,
    **kwargs: Any,
) -> ChatClient:
    """Construct a :class:`ChatClient` from a base URL or a full endpoint."""
    url = chat_completions_url or base_url
    return ChatClient(url=url, api_key=api_key, **kwargs)


__all__ = ["APIError", "ChatResult", "ChatClient", "build_client", "RETRYABLE_STATUS"]
