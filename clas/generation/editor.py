"""The instruction-following editing client.

One call edits one image with one instruction, mirroring Eq. 1::

    I_gen = G(I_norm, p)

The client only handles transport and decoding; prompting policy lives in
:mod:`clas.generation.prompts` and quality policy in :mod:`clas.quality`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from PIL import Image

from ..config import EditAPIConfig
from ..utils.http import APIError, ChatClient, ChatResult
from ..utils.image import encode_image, encode_path, resize_max_side
from ..utils.parsing import ResponseFormatError, fetch_image_bytes

EDIT_SYSTEM_HINT = (
    "You are an image editing model. Apply the requested edit to the input image "
    "and return the edited image."
)


@dataclass
class EditResult:
    """One editing call: the image plus what it cost."""

    image: Optional[Image.Image]
    latency_s: float = 0.0
    download_s: float = 0.0
    usage: Dict[str, Any] = None  # type: ignore[assignment]
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = {}

    @property
    def ok(self) -> bool:
        return self.image is not None


class InstructionEditor:
    """Thin wrapper over a GPT-Image-2 compatible editing endpoint."""

    def __init__(self, config: Optional[EditAPIConfig] = None,
                 client: Optional[ChatClient] = None) -> None:
        self.config = config or EditAPIConfig()
        self._client = client

    @property
    def client(self) -> ChatClient:
        if self._client is None:
            self._client = ChatClient(
                url=self.config.chat_completions_url(),
                api_key=self.config.api_key,
                timeout=self.config.timeout,
                max_retries=self.config.max_http_retries,
                verify_tls=self.config.verify_tls,
                proxy=self.config.proxy,
            )
        return self._client

    # -- public API --------------------------------------------------------
    def edit(self, image: Image.Image, prompt: str,
             max_side: int = 1024, quality: int = 90) -> EditResult:
        """Edit a PIL image with a text instruction."""
        prepared = resize_max_side(image.convert("RGB"), max_side)
        payload, mime = encode_image(prepared, quality)
        return self._call(prompt, payload, mime)

    def edit_path(self, path: str, prompt: str, max_side: int = 1024,
                  quality: int = 90) -> EditResult:
        """Edit an image on disk with a text instruction."""
        payload, mime = encode_path(path, max_side=max_side, quality=quality)
        return self._call(prompt, payload, mime)

    # -- transport ---------------------------------------------------------
    def _call(self, prompt: str, payload: str, mime: str) -> EditResult:
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{payload}"}},
            ],
        }]
        try:
            result: ChatResult = self.client.chat(self.config.model, messages)
        except APIError as exc:
            return EditResult(image=None, error=str(exc))

        try:
            raw = fetch_image_bytes(result.content,
                                    session=self.client._session(),  # noqa: SLF001
                                    timeout=120)
        except (ResponseFormatError, Exception) as exc:  # noqa: BLE001
            return EditResult(image=None, latency_s=result.latency_s,
                              usage=result.usage, error=f"decode: {exc}")

        try:
            image = Image.open(_buffer(raw)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            return EditResult(image=None, latency_s=result.latency_s,
                              usage=result.usage, error=f"open: {exc}")

        return EditResult(image=image, latency_s=result.latency_s,
                          usage=result.usage)


def _buffer(data: bytes):
    import io

    return io.BytesIO(data)


__all__ = ["EditResult", "InstructionEditor", "EDIT_SYSTEM_HINT"]
