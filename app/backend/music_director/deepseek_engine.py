from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import os
from types import SimpleNamespace
from typing import Any

from .agent_engine import (
    CompiledStageRequest,
    OpenAIAgentEngine,
    ProviderStageError,
    RunnerCallable,
)
from .models import RunUsage
from .credentials import MacOSKeychainCredentialStore


DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
ENGINE_VERSION = "deepseek-chat-completions-v4"
STRUCTURED_OUTPUT_MAX_TOKENS = 8_192
STAGE_REQUEST_COMPILER_VERSION = "deepseek-chat-completions-stage-v1"
TOKEN_ESTIMATOR_VERSION = "utf8-bytes-ceil-div-3-v1"
SCHEMA_EXAMPLE_MAX_CHARACTERS = 6_000
REQUEST_TIMEOUT_SECONDS = 180.0


def compile_deepseek_stage_request(
    *,
    name: str,
    instructions: str,
    output_type: type[Any],
    prompt: str,
    model: str,
    base_url: str,
) -> CompiledStageRequest:
    """Compile the exact secret-free request used for both forecast and submission."""

    schema = output_type.model_json_schema()
    serialized_schema = json.dumps(schema, ensure_ascii=False)
    example_suffix = ""
    if len(serialized_schema) <= SCHEMA_EXAMPLE_MAX_CHARACTERS:
        example_suffix = (
            "\nStage-specific example shape (illustrative values only; replace them with real decisions):\n"
            + json.dumps(_schema_example(schema), ensure_ascii=False)
        )
    system_message = (
        f"{instructions}\n\n"
        f"For the {name} stage, return only one valid JSON object. Do not use Markdown fences. "
        "Do not repeat a collection key inside an item of that same collection; "
        "for example, sections must directly contain section objects, never another sections wrapper. "
        "The JSON must satisfy this schema:\n"
        + serialized_schema
        + example_suffix
    )
    provider_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": STRUCTURED_OUTPUT_MAX_TOKENS,
        "extra_body": {"thinking": {"type": "disabled"}},
        "stream": False,
    }
    canonical_payload = {
        "compiler_version": STAGE_REQUEST_COMPILER_VERSION,
        "engine": "deepseek",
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
        provider="deepseek",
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
                        provider_payload["messages"],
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


class DeepSeekAgentEngine(OpenAIAgentEngine):
    """DeepSeek text-agent adapter using its OpenAI-compatible Chat API."""

    engine_name = "deepseek"
    engine_version = ENGINE_VERSION
    trace_engine = "deepseek-chat-completions"

    def __init__(
        self,
        model: str | None = None,
        *,
        reasoning_effort: str | None = None,
        runner: RunnerCallable | None = None,
        credential_store: MacOSKeychainCredentialStore | None = None,
        base_url: str | None = None,
    ):
        super().__init__(
            model=model or os.environ.get("AMD_DEEPSEEK_MODEL", DEFAULT_MODEL),
            reasoning_effort=reasoning_effort or os.environ.get("AMD_REASONING_EFFORT", "low"),
            runner=runner,
        )
        self.credential_store = credential_store or MacOSKeychainCredentialStore()
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)

    @staticmethod
    def sdk_installed() -> bool:
        return importlib.util.find_spec("openai") is not None

    def api_key(self) -> str | None:
        return self.credential_store.get() or os.environ.get("DEEPSEEK_API_KEY")

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    def with_model(self, model: str) -> "DeepSeekAgentEngine":
        return DeepSeekAgentEngine(
            model=model,
            reasoning_effort=self.reasoning_effort,
            runner=self._runner,
            credential_store=self.credential_store,
            base_url=self.base_url,
        )

    def _compile_stage_request(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
    ) -> CompiledStageRequest:
        return compile_deepseek_stage_request(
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

        from openai import AsyncOpenAI

        if compiled.compiler_version != STAGE_REQUEST_COMPILER_VERSION:
            raise ValueError("DeepSeek stage request compiler version is not executable")
        client = AsyncOpenAI(
            api_key=self.api_key(),
            base_url=self.base_url,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response = await client.chat.completions.create(**compiled.provider_payload)
        source_usage = response.usage
        usage = SimpleNamespace(
            requests=1,
            input_tokens=getattr(source_usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(source_usage, "completion_tokens", 0) or 0,
        )
        choice = response.choices[0]
        content = choice.message.content
        receipt = {
            "response_content": content,
            "usage": RunUsage(
                requests=1,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.input_tokens + usage.output_tokens,
            ),
            "usage_completeness": "COMPLETE",
            "provider_request_id": getattr(response, "id", None),
            "finish_reason": getattr(choice, "finish_reason", None),
        }
        if not content:
            raise ProviderStageError(
                "DeepSeek returned an empty structured response",
                error_code="PROVIDER_RESPONSE_EMPTY",
                **receipt,
            )
        return SimpleNamespace(
            final_output=content,
            context_wrapper=SimpleNamespace(usage=usage),
            response_content=content,
            provider_request_id=getattr(response, "id", None),
            finish_reason=getattr(choice, "finish_reason", None),
            output_normalizer=_flatten_redundant_collection_wrappers,
        )


def _validate_structured_content(content: str, output_type: type[Any]) -> Any:
    """Validate provider JSON after one semantics-preserving wrapper normalization."""

    payload = json.loads(content)
    return output_type.model_validate(_flatten_redundant_collection_wrappers(payload))


def _flatten_redundant_collection_wrappers(value: Any) -> Any:
    if isinstance(value, list):
        return [_flatten_redundant_collection_wrappers(item) for item in value]
    if not isinstance(value, dict):
        return value

    normalized: dict[str, Any] = {}
    for key, child in value.items():
        normalized_child = _flatten_redundant_collection_wrappers(child)
        if isinstance(normalized_child, list):
            flattened: list[Any] = []
            for item in normalized_child:
                if (
                    isinstance(item, dict)
                    and set(item) == {key}
                    and isinstance(item[key], list)
                ):
                    flattened.extend(item[key])
                else:
                    flattened.append(item)
            normalized_child = flattened
        normalized[key] = normalized_child
    # DeepSeek occasionally represents an omitted optional vocal plan as an
    # empty SongPlan object. When the same response does not require vocals,
    # treat that as omission instead of spending another model call repairing
    # a serialization detail. No lyric content is discarded here.
    if "arrangement" in normalized and "generation_package" in normalized:
        song_plan = normalized.get("song_plan")
        package = normalized.get("generation_package")
        if (
            isinstance(song_plan, dict)
            and not song_plan.get("sections")
            and isinstance(package, dict)
            and package.get("vocal_status") != "required"
        ):
            normalized["song_plan"] = None
            normalized["vocal_design"] = None
    return normalized


def _schema_example(schema: dict[str, Any]) -> Any:
    """Build a deterministic stage-specific example without inventing domain decisions."""

    def resolve(node: dict[str, Any]) -> dict[str, Any]:
        reference = node.get("$ref")
        if not isinstance(reference, str) or not reference.startswith("#/"):
            return node
        resolved: Any = schema
        for part in reference[2:].split("/"):
            resolved = resolved[part.replace("~1", "/").replace("~0", "~")]
        return resolved if isinstance(resolved, dict) else node

    def sample(node: dict[str, Any], depth: int = 0) -> Any:
        if depth > 8:
            return "value"
        node = resolve(node)
        if "default" in node:
            return node["default"]
        for union_key in ("anyOf", "oneOf"):
            choices = node.get(union_key)
            if isinstance(choices, list):
                non_null = [choice for choice in choices if choice.get("type") != "null"]
                return sample((non_null or choices)[0], depth + 1)
        if "enum" in node:
            return node["enum"][0]
        if "const" in node:
            return node["const"]
        node_type = node.get("type")
        if node_type == "object" or "properties" in node:
            properties = node.get("properties", {})
            if properties:
                return {key: sample(value, depth + 1) for key, value in properties.items()}
            additional = node.get("additionalProperties")
            if isinstance(additional, dict):
                return {"key": sample(additional, depth + 1)}
            return {}
        if node_type == "array":
            return [sample(node.get("items", {}), depth + 1)]
        if node_type == "integer":
            return int(node.get("minimum", 1))
        if node_type == "number":
            return float(node.get("minimum", 0.5))
        if node_type == "boolean":
            return True
        if node_type == "null":
            return None
        return "example"

    return sample(schema)
