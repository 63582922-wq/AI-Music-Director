from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import httpx

from .credentials import MacOSKeychainCredentialStore
from .minimax_music_adapter import (
    MINIMAX_MUSIC_ENVIRONMENT_VARIABLE,
    MINIMAX_MUSIC_KEYCHAIN_SERVICE,
)


MINIMAX_VISION_BASE_URL = "https://api.minimaxi.com"
MINIMAX_VISION_ENDPOINT = "/v1/coding_plan/vlm"
MINIMAX_VISION_CAPABILITY_ID = "minimax-token-plan-vlm"
MINIMAX_VISION_ADAPTER_VERSION = "minimax-vision-v1"
MAX_VISION_INPUT_BYTES = 15 * 1024 * 1024
MAX_VISION_OUTPUT_CHARACTERS = 50_000
SUPPORTED_IMAGE_MEDIA_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif"}
)


DEFAULT_MUSIC_CREATIVE_VISION_PROMPT = """请分析这张图片，作为音乐创作的视觉证据。
只陈述你能从图片直接观察到的内容，并按以下结构回答：
1. 可观察事实：主体、环境、文字、构图、色彩、光线、空间与视觉节奏；
2. 可能的音乐转译：情绪张力、速度感、密度、配器、音色、动态与结构建议；这些必须明确标为创作解释，不是假装图片规定了音乐；
3. 不确定性：看不清、存在歧义或无法由图片证明的内容。
不要推断作者身份、版权、拍摄地点或未显示的故事。不要模仿命名艺术家或现有作品。"""


class MiniMaxVisionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int | None = None,
        trace_id: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.trace_id = trace_id
        self.retryable = retryable


@dataclass(frozen=True)
class MiniMaxVisionResult:
    content: str
    prompt: str
    trace_id: str | None
    analyzed_at: datetime
    provider: str = "minimax_vision"
    capability_id: str = MINIMAX_VISION_CAPABILITY_ID
    adapter_version: str = MINIMAX_VISION_ADAPTER_VERSION
    endpoint: str = MINIMAX_VISION_ENDPOINT


CredentialReader = Callable[[], str | None]


class MiniMaxVisionAdapter:
    """One-shot MiniMax Token Plan VLM adapter with no automatic retry.

    The same Token Plan credential may cover music and vision, but the calls are
    deliberately separate. This adapter cannot create music, images, or video.
    """

    def __init__(
        self,
        *,
        credential_store: MacOSKeychainCredentialStore | None = None,
        credential_reader: CredentialReader | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 90.0,
    ) -> None:
        self._credential_store = credential_store or MacOSKeychainCredentialStore(
            service=MINIMAX_MUSIC_KEYCHAIN_SERVICE
        )
        self._credential_reader = credential_reader
        self.base_url = (base_url or MINIMAX_VISION_BASE_URL).rstrip("/")
        self._transport = transport
        self._timeout_seconds = timeout_seconds

    def api_key(self) -> str | None:
        if self._credential_reader is not None:
            secret = self._credential_reader()
        else:
            secret = self._credential_store.get()
            if not secret:
                secret = os.environ.get(MINIMAX_MUSIC_ENVIRONMENT_VARIABLE)
        normalized = (secret or "").strip()
        return normalized or None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    async def analyze(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        prompt: str | None = None,
    ) -> MiniMaxVisionResult:
        if not image_bytes:
            raise MiniMaxVisionError("MiniMax Vision image is empty", code="EMPTY_IMAGE")
        if len(image_bytes) > MAX_VISION_INPUT_BYTES:
            raise MiniMaxVisionError(
                "MiniMax Vision image exceeds the local 15 MB limit",
                code="IMAGE_TOO_LARGE",
            )
        normalized_media_type = media_type.strip().lower()
        if normalized_media_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
            raise MiniMaxVisionError(
                "MiniMax Vision supports PNG, JPEG, WebP, or GIF",
                code="IMAGE_TYPE_UNSUPPORTED",
            )
        resolved_prompt = (prompt or DEFAULT_MUSIC_CREATIVE_VISION_PROMPT).strip()
        if not resolved_prompt or len(resolved_prompt) > 4_000:
            raise MiniMaxVisionError(
                "MiniMax Vision prompt must contain 1 to 4000 characters",
                code="VISION_PROMPT_INVALID",
            )
        api_key = self.api_key()
        if not api_key:
            raise MiniMaxVisionError(
                "MiniMax Token Plan Key is not configured",
                code="CREDENTIAL_MISSING",
            )

        data_uri = (
            f"data:{normalized_media_type};base64,"
            f"{base64.b64encode(image_bytes).decode('ascii')}"
        )
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "authorization": f"Bearer {api_key}",
                    "accept": "application/json",
                    "content-type": "application/json",
                    "user-agent": "AI-Music-Director/0.7",
                },
                timeout=httpx.Timeout(self._timeout_seconds),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.post(
                    MINIMAX_VISION_ENDPOINT,
                    json={"prompt": resolved_prompt, "image_url": data_uri},
                )
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MiniMaxVisionError(
                "MiniMax Vision could not reach the provider; no automatic retry was made",
                code="VISION_NETWORK_ERROR",
                retryable=True,
            ) from exc

        trace_id = _trace_id(response)
        if not 200 <= response.status_code < 300:
            message, provider_code = _safe_error(response, api_key)
            raise MiniMaxVisionError(
                message,
                code=provider_code,
                status_code=response.status_code,
                trace_id=trace_id,
                retryable=response.status_code >= 500,
            )
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise MiniMaxVisionError(
                "MiniMax Vision returned a non-JSON response",
                code="VISION_INVALID_RESPONSE",
                trace_id=trace_id,
            ) from exc
        if not isinstance(payload, dict):
            raise MiniMaxVisionError(
                "MiniMax Vision response shape is invalid",
                code="VISION_INVALID_RESPONSE",
                trace_id=trace_id,
            )
        base_resp = payload.get("base_resp")
        if isinstance(base_resp, dict) and base_resp.get("status_code") not in (None, 0):
            raise MiniMaxVisionError(
                _safe_text(base_resp.get("status_msg"), api_key)
                or "MiniMax Vision rejected the analysis request",
                code=f"MINIMAX_{base_resp.get('status_code')}",
                trace_id=trace_id,
            )
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            raise MiniMaxVisionError(
                "MiniMax Vision returned no analysis content",
                code="VISION_EMPTY_RESPONSE",
                trace_id=trace_id,
            )
        normalized_content = content.strip()
        if len(normalized_content) > MAX_VISION_OUTPUT_CHARACTERS:
            raise MiniMaxVisionError(
                "MiniMax Vision response exceeds the 50000 character evidence limit",
                code="VISION_RESPONSE_TOO_LARGE",
                trace_id=trace_id,
            )
        return MiniMaxVisionResult(
            content=normalized_content,
            prompt=resolved_prompt,
            trace_id=trace_id,
            analyzed_at=datetime.now(timezone.utc),
        )


def _trace_id(response: httpx.Response) -> str | None:
    for key in ("trace-id", "x-trace-id", "trace_id"):
        value = response.headers.get(key)
        if value and len(value) <= 200:
            return value
    return None


def _safe_error(response: httpx.Response, secret: str) -> tuple[str, str]:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        base_resp = payload.get("base_resp")
        if isinstance(base_resp, dict):
            code = base_resp.get("status_code")
            message = _safe_text(base_resp.get("status_msg"), secret)
            return message or "MiniMax Vision rejected the request", f"MINIMAX_{code}"
        message = _safe_text(payload.get("message") or payload.get("error"), secret)
        if message:
            return message, f"VISION_HTTP_{response.status_code}"
    return "MiniMax Vision rejected the request", f"VISION_HTTP_{response.status_code}"


def _safe_text(value: object, secret: str) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.replace(secret, "[REDACTED]").replace("\r", " ").replace("\n", " ").strip()
    return cleaned[:600] or None


__all__ = [
    "DEFAULT_MUSIC_CREATIVE_VISION_PROMPT",
    "MINIMAX_VISION_ADAPTER_VERSION",
    "MINIMAX_VISION_CAPABILITY_ID",
    "MINIMAX_VISION_ENDPOINT",
    "MiniMaxVisionAdapter",
    "MiniMaxVisionError",
    "MiniMaxVisionResult",
]
