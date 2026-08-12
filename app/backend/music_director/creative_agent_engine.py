from __future__ import annotations

from typing import Any

from .agent_engine import CompiledStageRequest, OpenAIAgentEngine, StageAttempt
from .deepseek_engine import DeepSeekAgentEngine
from .minimax_m3_engine import MiniMaxM3AgentEngine
from .models import DirectionRun


# v2 records that fallback is scoped to a failed stage.  Historical runs keep
# their original version and remain interpretable as whole-run fallback data.
ENGINE_VERSION = "creative-agent-minimax-m3-primary-deepseek-stage-fallback-v2"


class CreativeAgentEngine(OpenAIAgentEngine):
    """Stable product engine with an auditable primary/fallback route."""

    engine_name = "creative_agent"
    engine_version = ENGINE_VERSION
    trace_engine = "creative-agent-router"

    def __init__(
        self,
        *,
        primary: MiniMaxM3AgentEngine,
        fallback: DeepSeekAgentEngine,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        super().__init__(model=f"{primary.model} -> {fallback.model}")

    def credentials_available(self) -> bool:
        return self.primary.credentials_available() or self.fallback.credentials_available()

    def availability(self) -> str:
        primary = self.primary.availability()
        fallback = self.fallback.availability()
        if primary in {"READY", "TEST_RUNNER"}:
            return primary
        if fallback in {"READY", "TEST_RUNNER"}:
            return "READY" if fallback == "READY" else "TEST_RUNNER"
        return f"PRIMARY_{primary}__FALLBACK_{fallback}"

    def with_model(self, model: str) -> "CreativeAgentEngine":
        if model != self.model:
            raise ValueError("creative_agent model routing is fixed by the product configuration")
        return self

    def _compile_stage_request(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
    ) -> CompiledStageRequest:
        engine = self._initial_engine()
        return engine._compile_stage_request(name, instructions, output_type, prompt)

    def _compile_stage_request_for_attempt(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
        *,
        run: DirectionRun,
        stage_key: str,
    ) -> CompiledStageRequest:
        engine: OpenAIAgentEngine = self.primary
        # A fallback is deliberately scoped to the failed stage.  One
        # unavailable MiniMax request must not silently turn the rest of an
        # otherwise healthy creative run into a different model's work.  The
        # exception is a primary that was unavailable *before* the stage was
        # admitted: in that case the fallback is the only executable route.
        if (
            self.primary.availability() not in {"READY", "TEST_RUNNER"}
            or self._stage_uses_fallback(run, stage_key)
        ):
            engine = self.fallback
        return engine._compile_stage_request(name, instructions, output_type, prompt)

    async def _run_compiled_stage(self, compiled: CompiledStageRequest) -> Any:
        if compiled.provider == self.primary.engine_name:
            return await self.primary._run_compiled_stage(compiled)
        if compiled.provider == self.fallback.engine_name:
            return await self.fallback._run_compiled_stage(compiled)
        raise ValueError(f"creative_agent cannot execute provider {compiled.provider}")

    def _can_use_provider_fallback(
        self,
        run: DirectionRun,
        *,
        stage_key: str,
        failed_attempt: StageAttempt,
        exc: Exception,
    ) -> bool:
        del exc
        if failed_attempt.provider != self.primary.engine_name:
            return False
        if self.fallback.availability() not in {"READY", "TEST_RUNNER"}:
            return False
        if any(
            attempt.stage_key == stage_key
            and attempt.provider == self.fallback.engine_name
            for attempt in run.stage_attempts
        ):
            return False
        capsule = failed_attempt.failure_capsule
        return capsule is not None and capsule.failure_class in {
            "STRUCTURE",
            "TRANSIENT_PROVIDER",
            "TRUNCATED_RESPONSE",
            "TERMINAL_PROVIDER",
        }

    def _initial_engine(self) -> OpenAIAgentEngine:
        if self.primary.availability() in {"READY", "TEST_RUNNER"}:
            return self.primary
        return self.fallback

    def _stage_uses_fallback(self, run: DirectionRun, stage_key: str) -> bool:
        """Keep recovery on the provider selected for this one stage only.

        After a primary failure, the next attempt for the same stage is sent to
        DeepSeek.  If that fallback itself needs a structural repair or a
        transport retry, it remains on DeepSeek so the repair relates to the
        failed response.  Once the stage succeeds, the following stage returns
        to MiniMax-M3 as the primary.  This keeps model provenance truthful and
        avoids turning a one-off outage into a whole-run model switch.
        """

        stage_attempts = [
            attempt for attempt in run.stage_attempts if attempt.stage_key == stage_key
        ]
        if not stage_attempts:
            return False
        latest = stage_attempts[-1]
        if latest.provider == self.fallback.engine_name:
            return True
        if latest.provider != self.primary.engine_name or latest.status != "FAILED":
            return False
        capsule = latest.failure_capsule
        return capsule is not None and capsule.failure_class in {
            "STRUCTURE",
            "TRANSIENT_PROVIDER",
            "TRUNCATED_RESPONSE",
            "TERMINAL_PROVIDER",
        }


__all__ = ["CreativeAgentEngine", "ENGINE_VERSION"]
