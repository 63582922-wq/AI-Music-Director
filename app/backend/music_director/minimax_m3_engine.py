from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import httpx

from .agent_engine import (
    CompiledStageRequest,
    OpenAIAgentEngine,
    ProviderStageError,
    RunnerCallable,
)
from .credentials import MacOSKeychainCredentialStore
from .deepseek_engine import _flatten_redundant_collection_wrappers
from .models import RunUsage


DEFAULT_MODEL = "MiniMax-M3"
DEFAULT_BASE_URL = "https://api.minimaxi.com/anthropic"
MINIMAX_M3_KEYCHAIN_SERVICE = "com.cft.ai-music-director.minimax-m3-api-key"
MINIMAX_M3_ENVIRONMENT_VARIABLE = "MINIMAX_M3_API_KEY"
ENGINE_VERSION = "minimax-m3-anthropic-v1"
STAGE_REQUEST_COMPILER_VERSION = "minimax-m3-anthropic-stage-v1"
SOURCE_ADAPTER_VERSION = "minimax-m3-source-v1"
SOURCE_CAPABILITY_ID = "minimax-m3-multimodal"
MESSAGES_ENDPOINT = "/v1/messages"
EVIDENCE_ENDPOINT = "/anthropic/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
STRUCTURED_OUTPUT_MAX_TOKENS = 8_192
SOURCE_OUTPUT_MAX_TOKENS = 4_096
REQUEST_TIMEOUT_SECONDS = 180.0
SOURCE_TIMEOUT_SECONDS = 120.0
MAX_IMAGE_INPUT_BYTES = 10 * 1024 * 1024
MAX_SOURCE_OUTPUT_CHARACTERS = 50_000
SUPPORTED_IMAGE_MEDIA_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif"}
)


DEFAULT_MUSIC_CREATIVE_SOURCE_PROMPT = """请分析这张图片，作为音乐创作的视觉证据。
只陈述你能从图片直接观察到的内容，并按以下结构回答：
1. 可观察事实：主体、环境、文字、构图、色彩、光线、空间与视觉节奏；
2. 可能的音乐转译：情绪张力、速度感、密度、配器、音色、动态与结构建议；这些必须明确标为创作解释，不是假装图片规定了音乐；
3. 不确定性：看不清、存在歧义或无法由图片证明的内容。
不要推断作者身份、版权、拍摄地点或未显示的故事。不要模仿命名艺术家或现有作品。"""


class MiniMaxM3Error(RuntimeError):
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
class MiniMaxM3SourceResult:
    content: str
    prompt: str
    trace_id: str | None
    analyzed_at: datetime
    provider: str = "minimax_m3"
    capability_id: str = SOURCE_CAPABILITY_ID
    adapter_version: str = SOURCE_ADAPTER_VERSION
    endpoint: str = EVIDENCE_ENDPOINT


def compile_minimax_m3_stage_request(
    *,
    name: str,
    instructions: str,
    output_type: type[Any],
    prompt: str,
    model: str,
    base_url: str,
) -> CompiledStageRequest:
    """Compile the exact secret-free Anthropic-compatible request."""

    schema = output_type.model_json_schema()
    system = (
        f"{instructions}\n\n"
        f"For the {name} stage, return only one valid JSON object. "
        "Do not use Markdown fences or commentary outside the JSON. "
        "The JSON must satisfy this schema:\n"
        + json.dumps(schema, ensure_ascii=False)
    )
    provider_payload = {
        "model": model,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": STRUCTURED_OUTPUT_MAX_TOKENS,
        "temperature": 0.2,
        "stream": False,
    }
    canonical_payload = {
        "compiler_version": STAGE_REQUEST_COMPILER_VERSION,
        "engine": "minimax_m3",
        "base_url": base_url.rstrip("/"),
        "provider_payload": provider_payload,
    }
    canonical_json = json.dumps(
        canonical_payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return CompiledStageRequest(
        compiler_version=STAGE_REQUEST_COMPILER_VERSION,
        stage_name=name,
        instructions=instructions,
        prompt=prompt,
        provider="minimax_m3",
        model=model,
        output_type=output_type,
        provider_payload=provider_payload,
        canonical_json=canonical_json,
        request_sha256=hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        request_character_count=len(canonical_json),
        estimated_input_tokens=max(
            1,
            math.ceil(
                len(
                    json.dumps(
                        {"system": system, "messages": provider_payload["messages"]},
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
                / 3
            ),
        ),
        reserved_output_tokens=STRUCTURED_OUTPUT_MAX_TOKENS,
    )


class MiniMaxM3AgentEngine(OpenAIAgentEngine):
    """MiniMax-M3 creative Agent through the official Anthropic-compatible API."""

    engine_name = "minimax_m3"
    engine_version = ENGINE_VERSION
    trace_engine = "minimax-m3-anthropic"

    def __init__(
        self,
        model: str | None = None,
        *,
        runner: RunnerCallable | None = None,
        credential_store: MacOSKeychainCredentialStore | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(model=model or os.environ.get("AMD_MINIMAX_M3_MODEL", DEFAULT_MODEL), runner=runner)
        self.credential_store = credential_store or MacOSKeychainCredentialStore(
            service=MINIMAX_M3_KEYCHAIN_SERVICE
        )
        self.base_url = (base_url or os.environ.get("MINIMAX_M3_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self._transport = transport

    def api_key(self) -> str | None:
        secret = self.credential_store.get() or os.environ.get(MINIMAX_M3_ENVIRONMENT_VARIABLE)
        normalized = (secret or "").strip()
        return normalized or None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    def availability(self) -> str:
        if self._runner is not None:
            return "TEST_RUNNER"
        if not self.credentials_available():
            return "CREDENTIAL_MISSING"
        return "READY"

    def with_model(self, model: str) -> "MiniMaxM3AgentEngine":
        return MiniMaxM3AgentEngine(
            model=model,
            runner=self._runner,
            credential_store=self.credential_store,
            base_url=self.base_url,
            transport=self._transport,
        )

    def _compile_stage_request(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
    ) -> CompiledStageRequest:
        return compile_minimax_m3_stage_request(
            name=name,
            instructions=instructions,
            output_type=output_type,
            prompt=prompt,
            model=self.model,
            base_url=self.base_url,
        )

    async def _run_compiled_stage(self, compiled: CompiledStageRequest) -> Any:
        if self._runner is not None:
            return await super()._run_compiled_stage(compiled)
        if compiled.compiler_version != STAGE_REQUEST_COMPILER_VERSION:
            raise ValueError("MiniMax-M3 stage request compiler version is not executable")
        payload, response = await self._post_messages(compiled.provider_payload)
        usage = _usage_from_payload(payload)
        content = _text_from_payload(payload)
        request_id = _request_id(payload, response)
        stop_reason = payload.get("stop_reason") if isinstance(payload, dict) else None
        receipt = {
            "response_content": content,
            "usage": usage,
            "usage_completeness": "COMPLETE" if _has_usage(payload) else "PROVIDER_OMITTED",
            "provider_request_id": request_id,
            "finish_reason": stop_reason if isinstance(stop_reason, str) else None,
        }
        if not content:
            raise ProviderStageError(
                "MiniMax-M3 returned an empty structured response",
                error_code="PROVIDER_RESPONSE_EMPTY",
                **receipt,
            )
        usage_namespace = SimpleNamespace(
            requests=1,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
        return SimpleNamespace(
            final_output=_strip_json_fence(content),
            context_wrapper=SimpleNamespace(usage=usage_namespace),
            response_content=content,
            provider_request_id=request_id,
            finish_reason=stop_reason,
            output_normalizer=_flatten_redundant_collection_wrappers,
        )

    async def analyze(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        prompt: str | None = None,
    ) -> MiniMaxM3SourceResult:
        if not image_bytes:
            raise MiniMaxM3Error("MiniMax-M3 image is empty", code="EMPTY_IMAGE")
        if len(image_bytes) > MAX_IMAGE_INPUT_BYTES:
            raise MiniMaxM3Error(
                "MiniMax-M3 image exceeds the official 10 MB message limit",
                code="IMAGE_TOO_LARGE",
            )
        normalized_media_type = media_type.strip().lower()
        if normalized_media_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
            raise MiniMaxM3Error(
                "MiniMax-M3 supports PNG, JPEG, WebP, or GIF image sources",
                code="IMAGE_TYPE_UNSUPPORTED",
            )
        resolved_prompt = (prompt or DEFAULT_MUSIC_CREATIVE_SOURCE_PROMPT).strip()
        if not resolved_prompt or len(resolved_prompt) > 4_000:
            raise MiniMaxM3Error(
                "MiniMax-M3 source prompt must contain 1 to 4000 characters",
                code="VISION_PROMPT_INVALID",
            )
        encoded = base64.b64encode(image_bytes).decode("ascii")
        provider_payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": normalized_media_type,
                                "data": encoded,
                            },
                        },
                        {"type": "text", "text": resolved_prompt},
                    ],
                }
            ],
            "max_tokens": SOURCE_OUTPUT_MAX_TOKENS,
            "temperature": 0.2,
            "stream": False,
        }
        try:
            payload, response = await self._post_messages(
                provider_payload,
                timeout_seconds=SOURCE_TIMEOUT_SECONDS,
            )
        except ProviderStageError as exc:
            raise MiniMaxM3Error(
                str(exc),
                code=exc.error_code or "VISION_PROVIDER_ERROR",
                trace_id=exc.provider_request_id,
                retryable=exc.retryable,
            ) from exc
        content = _text_from_payload(payload)
        trace_id = _request_id(payload, response)
        if not content:
            raise MiniMaxM3Error(
                "MiniMax-M3 returned no image analysis content",
                code="VISION_EMPTY_RESPONSE",
                trace_id=trace_id,
            )
        normalized_content = content.strip()
        if len(normalized_content) > MAX_SOURCE_OUTPUT_CHARACTERS:
            raise MiniMaxM3Error(
                "MiniMax-M3 image analysis exceeds the local evidence limit",
                code="VISION_RESPONSE_TOO_LARGE",
                trace_id=trace_id,
            )
        return MiniMaxM3SourceResult(
            content=normalized_content,
            prompt=resolved_prompt,
            trace_id=trace_id,
            analyzed_at=datetime.now(timezone.utc),
        )

    async def _post_messages(
        self,
        provider_payload: dict[str, Any],
        *,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
    ) -> tuple[dict[str, Any], httpx.Response]:
        api_key = self.api_key()
        if not api_key:
            raise ProviderStageError(
                "MiniMax-M3 API key is not configured",
                error_code="PROVIDER_CREDENTIAL_MISSING",
            )
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "accept": "application/json",
                    "content-type": "application/json",
                    "user-agent": "AI-Music-Director/0.8",
                },
                timeout=httpx.Timeout(timeout_seconds),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.post(MESSAGES_ENDPOINT, json=provider_payload)
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise ProviderStageError(
                "MiniMax-M3 could not reach the provider",
                error_code="PROVIDER_TRANSPORT_ERROR",
                retryable=True,
            ) from exc
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise ProviderStageError(
                "MiniMax-M3 returned a non-JSON response",
                provider_request_id=_request_id({}, response),
                error_code="PROVIDER_RESPONSE_INVALID",
                retryable=response.status_code >= 500,
            ) from exc
        if not isinstance(payload, dict):
            raise ProviderStageError(
                "MiniMax-M3 response shape is invalid",
                provider_request_id=_request_id({}, response),
                error_code="PROVIDER_RESPONSE_INVALID",
                retryable=response.status_code >= 500,
            )
        if not 200 <= response.status_code < 300:
            message = _safe_provider_error(payload, api_key)
            lower = message.lower()
            filtered = any(marker in lower for marker in ("content policy", "sensitive", "safety"))
            error_code = (
                "PROVIDER_RESPONSE_FILTERED"
                if filtered
                else "PROVIDER_CREDENTIAL_REJECTED"
                if response.status_code in {401, 403}
                else f"PROVIDER_HTTP_{response.status_code}"
            )
            raise ProviderStageError(
                message,
                provider_request_id=_request_id(payload, response),
                error_code=error_code,
                retryable=response.status_code in {408, 409, 429} or response.status_code >= 500,
            )
        return payload, response


def _has_usage(payload: dict[str, Any]) -> bool:
    return isinstance(payload.get("usage"), dict)


def _usage_from_payload(payload: dict[str, Any]) -> RunUsage:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return RunUsage(requests=1)
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    return RunUsage(
        requests=1,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def _text_from_payload(payload: dict[str, Any]) -> str:
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts).strip()


def _strip_json_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```json") and stripped.endswith("```"):
        return stripped[7:-3].strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        return stripped[3:-3].strip()
    return stripped


def _request_id(payload: dict[str, Any], response: httpx.Response) -> str | None:
    value = payload.get("id")
    if isinstance(value, str) and len(value) <= 240:
        return value
    for key in ("request-id", "x-request-id", "trace-id", "x-trace-id"):
        value = response.headers.get(key)
        if value and len(value) <= 240:
            return value
    return None


def _safe_provider_error(payload: dict[str, Any], secret: str) -> str:
    error = payload.get("error")
    value: Any = None
    if isinstance(error, dict):
        value = error.get("message") or error.get("type")
    elif isinstance(error, str):
        value = error
    if value is None:
        value = payload.get("message")
    text = value if isinstance(value, str) else "MiniMax-M3 rejected the request"
    return " ".join(text.replace(secret, "[REDACTED]").split())[:600]


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_MUSIC_CREATIVE_SOURCE_PROMPT",
    "ENGINE_VERSION",
    "MINIMAX_M3_KEYCHAIN_SERVICE",
    "MiniMaxM3AgentEngine",
    "MiniMaxM3Error",
    "MiniMaxM3SourceResult",
    "compile_minimax_m3_stage_request",
]
