from __future__ import annotations

import asyncio
import logging
import os
from time import perf_counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import BinaryIO, Iterator
from urllib.parse import quote
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

logger = logging.getLogger(__name__)

from .agent_engine import AgentEngineUnavailableError
from .audio_evidence import AudioEvidenceContractError
from .audio_review import audio_review_capabilities
from .audio_assets import (
    AudioAssetError,
    AudioAssetStore,
    AudioAssetUnavailableError,
    MAX_AUDIO_BYTES,
)
from .credentials import (
    CredentialStoreError,
    EnvironmentCredentialStore,
    MacOSKeychainCredentialStore,
    credential_storage_kind,
)
from .deepseek_engine import DeepSeekAgentEngine
from .minimax_m3_engine import (
    MINIMAX_M3_KEYCHAIN_SERVICE,
    MiniMaxM3AgentEngine,
    MiniMaxM3Error,
)
from .eleven_music_adapter import (
    ELEVEN_MUSIC_MODEL_ID,
    ElevenMusicAdapter,
    ElevenMusicError,
)
from .generation import GenerationPreflightError
from .generation_reconciliation import (
    GenerationReconciliationError,
    GenerationReconciliationRecord,
    UnknownSubmissionReconciliation,
)
from .generation_projection import GenerationProjectionPreview
from .minimax_generation import MINIMAX_DEFAULT_MODEL_ID
from .minimax_music_adapter import (
    MiniMaxMusicAdapter,
    MiniMaxMusicError,
)
from .mureka_music_adapter import (
    MUREKA_MODEL_ID,
    MurekaMusicAdapter,
    MurekaMusicError,
)
from .minimax_vision_adapter import MiniMaxVisionError
from .stable_audio_adapter import (
    STABLE_AUDIO_MODEL_ID,
    StableAudioAdapter,
    StableAudioError,
)
from .sunoapi_adapter import (
    SUNOAPI_KEYCHAIN_SERVICE,
    SunoApiAdapter,
    SunoApiError,
)
from .music_model_passports import music_model_passport_registry
from .lyrics_translation import (
    LyricsTranslationContractError,
    LyricsTranslationError,
    LyricsTranslationUnavailableError,
)
from .observability import configure_observability, emit_event, normalize_request_id
from .models import (
    AssessTakeRequest,
    AnalyzeCreativeSourceRequest,
    AutonomousGenerationPreview,
    AutonomousGenerationPreviewRequest,
    AudioEvidenceMarker,
    AudioReviewCapability,
    AudioSourceRightsBasis,
    BindSunoApiTaskIdRequest,
    CapabilitiesResponse,
    CreateGenerationJobRequest,
    ConfirmGenerationBatchRequest,
    ConfirmGenerationRequest,
    CreateAudioEvidenceRequest,
    CreateProjectRequest,
    CreateRunRevisionRequest,
    CreateUserRevisionRequest,
    CreateTakeFeedbackRevisionRequest,
    CreateSearchRoundRequest,
    ConfirmGenerationNoResultRequest,
    CreationModeCapability,
    CreativeProject,
    CreativeSearchRound,
    CreativeSourceAsset,
    CreativeSourceFidelity,
    CreativeSourceUse,
    DirectionRunPreflight,
    DirectionRun,
    EvaluateTakeRequest,
    ExecuteGenerationJobRequest,
    GenerationJob,
    GenerationBatch,
    GenerationBatchPreview,
    GenerationBatchPreviewRequest,
    GenerationProjectionRequest,
    GenerationTake,
    LyricTranslationArtifact,
    HealthResponse,
    MediaHealthReport,
    DeletePreview,
    PersonalTasteProfile,
    ProjectSummary,
    TrashEntry,
    MusicModelPassportRegistry,
    ProviderCredentialRequest,
    ProviderStatus,
    ProviderBenchmarkSnapshot,
    ProviderVerification,
    SelectRunRequest,
    RunPreflightRequest,
    RunQualityReview,
    RunRecovery,
    RunRevisionPreflightRequest,
    UserRevisionPreflightRequest,
    SelectGenerationBatchTakeRequest,
    RetryGenerationVerificationRequest,
    RevalidateQuarantinedAudioRequest,
    ReleasePackageRequest,
    ResumeGenerationBatchRequest,
    StartRunRequest,
    TakeAcceptanceAssessment,
    TakeFeedbackRevisionPreflightRequest,
    UpdateProjectRequest,
    UpdateAudioEvidenceRequest,
    UpdateCreativeSourceRequest,
    UpdatePersonalTasteSignalRequest,
)
from .voice_profiles import VoiceProfile
from .repository import (
    InvalidProjectIdError,
    JsonProjectRepository,
    ProjectNotFoundError,
    RepositoryDataError,
)
from .reference_audio import (
    MAX_REFERENCE_AUDIO_BYTES,
    ReferenceAudioError,
    ReferenceAudioStore,
    ReferenceAudioUnavailableError,
)
from .service import (
    AudioEvidenceNotFoundError,
    DuplicateAudioError,
    GenerationJobConflictError,
    GenerationJobNotFoundError,
    GenerationProviderUnavailableError,
    InvalidRunStateError,
    MusicDirectorService,
    PersonalTasteSignalNotFoundError,
    ProjectRevisionConflictError,
    ProjectTrashConflictError,
    RunConflictError,
    RunNotFoundError,
    RunPreflightConflictError,
    SearchRoundConflictError,
    SearchRoundNotFoundError,
    SourceAssetNotFoundError,
    SourceAnalysisConflictError,
    TakeNotFoundError,
)
from .release_package import ReleasePackageError
from .source_assets import (
    DuplicateSourceAssetError,
    MAX_SOURCE_BYTES,
    SourceAssetError,
    SourceAssetStore,
    SourceAssetUnavailableError,
)
from .take_acceptance import TakeAcceptanceContractError
from .take_comparison import (
    CreateTakeComparisonRequest,
    TakeComparisonContractError,
    TakeComparisonEvidence,
)
from .take_feedback import TakeFeedbackContractError, TakeFeedbackProposal
from .version import __version__


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("AMD_DATA_DIR", PROJECT_ROOT / "data" / "projects"))
ASSET_DIR = Path(os.environ.get("AMD_AUDIO_DIR", PROJECT_ROOT / "07_Assets" / "Audio"))
SOURCE_DIR = Path(os.environ.get("AMD_SOURCE_DIR", ASSET_DIR.parent / "Reference"))
AGENT_PROVIDER = os.environ.get("AMD_AGENT_PROVIDER", "creative_agent")
CREDENTIAL_STORAGE = credential_storage_kind()


def _credential_store(*, service: str, environment_variable: str):
    if CREDENTIAL_STORAGE == "render_environment":
        return EnvironmentCredentialStore(environment_variable)
    return MacOSKeychainCredentialStore(service=service)


def _credential_storage_error(exc: CredentialStoreError) -> HTTPException:
    cloud_managed = CREDENTIAL_STORAGE == "render_environment"
    return HTTPException(
        status_code=409 if cloud_managed else 503,
        detail={
            "code": "CLOUD_CREDENTIAL_MANAGED" if cloud_managed else "KEYCHAIN_WRITE_FAILED",
            "reason": str(exc),
        },
    )

credential_store = _credential_store(
    service="com.cft.ai-music-director.deepseek-api-key",
    environment_variable="DEEPSEEK_API_KEY",
)
deepseek_engine = DeepSeekAgentEngine(credential_store=credential_store)
minimax_m3_credential_store = _credential_store(
    service=MINIMAX_M3_KEYCHAIN_SERVICE,
    environment_variable="MINIMAX_M3_API_KEY",
)
minimax_m3_engine = MiniMaxM3AgentEngine(
    credential_store=minimax_m3_credential_store
)
eleven_credential_store = _credential_store(
    service="com.cft.ai-music-director.eleven-music-api-key",
    environment_variable="ELEVENLABS_API_KEY",
)
eleven_music_adapter = ElevenMusicAdapter(credential_store=eleven_credential_store)
minimax_credential_store = _credential_store(
    service="com.cft.ai-music-director.minimax-token-plan-subscription-key",
    environment_variable="MINIMAX_TOKEN_PLAN_API_KEY",
)
minimax_music_adapter = MiniMaxMusicAdapter(credential_store=minimax_credential_store)
mureka_credential_store = _credential_store(
    service="com.cft.ai-music-director.mureka-api-key",
    environment_variable="MUREKA_API_KEY",
)
mureka_music_adapter = MurekaMusicAdapter(credential_store=mureka_credential_store)
stability_credential_store = _credential_store(
    service="com.cft.ai-music-director.stability-api-key",
    environment_variable="STABILITY_API_KEY",
)
stable_audio_adapter = StableAudioAdapter(credential_store=stability_credential_store)
sunoapi_credential_store = _credential_store(
    service=SUNOAPI_KEYCHAIN_SERVICE,
    environment_variable="SUNOAPI_ORG_API_KEY",
)
sunoapi_adapter = SunoApiAdapter(credential_store=sunoapi_credential_store)

service = MusicDirectorService(
    JsonProjectRepository(DATA_DIR),
    deepseek_engine=deepseek_engine,
    minimax_m3_engine=minimax_m3_engine,
    audio_store=AudioAssetStore(ASSET_DIR),
    source_store=SourceAssetStore(SOURCE_DIR),
    reference_audio_store=ReferenceAudioStore(SOURCE_DIR),
    eleven_music_adapter=eleven_music_adapter,
    minimax_music_adapter=minimax_music_adapter,
    mureka_music_adapter=mureka_music_adapter,
    stable_audio_adapter=stable_audio_adapter,
    sunoapi_adapter=sunoapi_adapter,
)
_run_tasks: dict[str, asyncio.Task[DirectionRun]] = {}
_search_tasks: dict[str, asyncio.Task[CreativeSearchRound]] = {}
_generation_tasks: dict[str, asyncio.Task[GenerationJob]] = {}
_generation_batch_tasks: dict[str, asyncio.Task[GenerationBatch]] = {}


class RangeNotSatisfiableError(ValueError):
    pass


def _parse_audio_range(range_header: str, size_bytes: int) -> tuple[int, int]:
    """Parse one RFC 7233 byte range and return an inclusive start/end pair."""

    unit, separator, value = range_header.strip().partition("=")
    if separator != "=" or unit.lower() != "bytes" or "," in value:
        raise RangeNotSatisfiableError
    start_text, dash, end_text = value.strip().partition("-")
    if dash != "-" or (not start_text and not end_text):
        raise RangeNotSatisfiableError
    try:
        if start_text:
            start = int(start_text)
            end = int(end_text) if end_text else size_bytes - 1
            if start < 0 or start >= size_bytes or end < start:
                raise RangeNotSatisfiableError
            return start, min(end, size_bytes - 1)

        suffix_length = int(end_text)
        if suffix_length <= 0:
            raise RangeNotSatisfiableError
        return max(size_bytes - suffix_length, 0), size_bytes - 1
    except ValueError as exc:
        raise RangeNotSatisfiableError from exc


def _stream_audio(
    handle: BinaryIO,
    *,
    start: int,
    content_length: int,
    chunk_size: int = 64 * 1024,
) -> Iterator[bytes]:
    try:
        handle.seek(start)
        remaining = content_length
        while remaining:
            chunk = handle.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        handle.close()


def _audio_content_disposition(filename: str, *, download: bool) -> str:
    safe_name = Path(filename).name.replace("\r", "").replace("\n", "") or "audio"
    fallback = "".join(
        character if 32 <= ord(character) < 127 and character not in {'"', "\\"} else "_"
        for character in safe_name
    )
    return (
        f'{"attachment" if download else "inline"}; filename="{fallback}"; '
        f"filename*=UTF-8''{quote(safe_name, safe='')}"
    )


def _safe_audio_media_type(media_type: str) -> str:
    normalized = media_type.strip().lower()
    if normalized.startswith("audio/") and "\r" not in normalized and "\n" not in normalized:
        return normalized
    return "application/octet-stream"


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_observability()
    emit_event("service.started", operation="lifespan")
    try:
        service.recover_interrupted_runs()
        service.set_repository_integrity_status("READY")
    except RepositoryDataError:
        # Health must remain available to report the corrupt repository.
        service.set_repository_integrity_status("FAILED")
    try:
        yield
    finally:
        emit_event("service.stopped", operation="lifespan")

app = FastAPI(
    title="AI Music Director",
    version=__version__,
    description=(
        "Local-first music intelligence agent. Model and heuristic runs remain explicitly distinct; "
        "MiniMax-M3 is the primary creative model and supplies attributed image evidence; DeepSeek is the "
        "automatic text fallback. Duration plans "
        "bind creative structure to provider capabilities; autonomous music-provider generation "
        "require a zero-cost preflight plus a separate explicit authorization."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def record_request_lifecycle(request: Request, call_next):
    """Correlate local API work without logging bodies, headers, or queries."""

    path = request.url.path
    if path in {"/health", "/api/health"}:
        return await call_next(request)
    request_id = normalize_request_id(request.headers.get("x-request-id")) or uuid4().hex
    request.state.request_id = request_id
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        emit_event(
            "http.request.failed",
            level=logging.ERROR,
            request_id=request_id,
            method=request.method,
            path=path,
            duration_ms=round((perf_counter() - started) * 1000),
            error_type=type(exc).__name__,
        )
        raise
    response.headers["X-Request-ID"] = request_id
    emit_event(
        "http.request.completed",
        request_id=request_id,
        method=request.method,
        path=path,
        status_code=response.status_code,
        duration_ms=round((perf_counter() - started) * 1000),
    )
    return response


@app.get("/api/voice-profiles", response_model=list[VoiceProfile])
def list_voice_profiles() -> list[VoiceProfile]:
    return service.list_voice_profiles()


@app.post("/api/voice-profiles/mureka", response_model=VoiceProfile, status_code=status.HTTP_201_CREATED)
async def create_mureka_voice_profile(
    name: str = Form(..., min_length=1, max_length=120),
    rights_confirmed: bool = Form(...),
    file: UploadFile = File(...),
) -> VoiceProfile:
    content = await file.read(10 * 1024 * 1024 + 1)
    try:
        return await service.create_mureka_voice_profile(
            name=name,
            sample_filename=file.filename or "voice-sample.mp3",
            sample_bytes=content,
            rights_confirmed=rights_confirmed,
        )
    except MurekaMusicError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "reason": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/voice-profiles/{profile_id}", response_model=VoiceProfile)
def revoke_voice_profile(profile_id: str) -> VoiceProfile:
    try:
        return service.revoke_voice_profile(profile_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="声音不存在") from exc

@app.get("/health", response_model=HealthResponse)
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    repository_status = service.repository_integrity_status()
    media_status = service.registered_media_health_status()
    overall_status = "READY"
    try:
        service.assert_repository_storage_ready()
    except RepositoryDataError:
        repository_status = "FAILED"
        media_status = "UNKNOWN"
        overall_status = "DEGRADED"
    if repository_status == "FAILED":
        overall_status = "DEGRADED"
    if media_status == "DEGRADED":
        overall_status = "DEGRADED"
    active_engine = service.agent_engines.get(AGENT_PROVIDER, service.creative_agent_engine)
    return HealthResponse(
        status=overall_status,
        components={
            "domain": "READY",
            "repository": repository_status,
            "registered_media": media_status,
            "registered_media_freshness": (
                "NOT_CHECKED"
                if media_status in {"NOT_CHECKED", "UNKNOWN"}
                else "LAST_EXPLICIT_AUDIT"
            ),
            "heuristic": "READY",
            "agent_provider": active_engine.engine_name.upper(),
            # Health is a liveness/readiness endpoint.  Credential and account
            # details belong to /api/providers, which is user-triggered and may
            # consult local secure storage.  Keeping those reads out of health
            # prevents platform probes and old browser tabs from blocking work.
            "agent_runtime": "CHECK_PROVIDER_SETTINGS",
            "credential": "CHECK_PROVIDER_SETTINGS",
            "generation_adapter": "ELEVEN_MUSIC_REGISTERED",
            "minimax_generation_adapter": "MINIMAX_MUSIC_REGISTERED",
            "mureka_generation_adapter": "MUREKA_MUSIC_REGISTERED",
            "stable_audio_adapter": "STABLE_AUDIO_REGISTERED",
            "sunoapi_org_adapter": "SUNOAPI_ORG_REGISTERED",
            "music_provider_routing": "CHECK_PROVIDER_SETTINGS",
            "minimax_m3_primary": "CHECK_PROVIDER_SETTINGS",
            "deepseek_fallback": "CHECK_PROVIDER_SETTINGS",
        },
    )


@app.get("/api/media-health", response_model=MediaHealthReport)
def media_health(
    verify_checksum: bool = Query(default=True),
) -> MediaHealthReport:
    try:
        report = service.media_health(verify_checksum=verify_checksum)
        service.set_repository_integrity_status("READY")
        return report
    except RepositoryDataError as exc:
        service.set_repository_integrity_status("FAILED")
        raise HTTPException(status_code=500, detail="Local project data failed validation") from exc


@app.get("/api/projects/{project_id}/media-health", response_model=MediaHealthReport)
def project_media_health(
    project_id: str,
    verify_checksum: bool = Query(default=True),
) -> MediaHealthReport:
    try:
        return service.media_health(project_id, verify_checksum=verify_checksum)
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    except RepositoryDataError as exc:
        service.set_repository_integrity_status("FAILED")
        raise HTTPException(status_code=500, detail="Local project data failed validation") from exc


@app.get("/api/capabilities", response_model=CapabilitiesResponse)
def capabilities() -> CapabilitiesResponse:
    common_outputs = ["creative_brief", "emotion_profile", "music_dna", "arrangement", "sound_plan", "generation_package", "critique"]
    definitions = [
        ("undecided", "开放创作", "optional", ["需要人工确认最终创作类型"]),
        (
            "vocal_song",
            "人声歌曲",
            "required",
            ["Agent 先完成歌词与人声方案；真实演唱音频必须另行预检并显式授权所选音乐模型"],
        ),
        ("instrumental_music", "器乐作品", "forbidden", ["不会引入歌词或主唱"]),
        ("screen_score", "影视配乐", "optional", ["只有文字输入；未连接视频理解与同步分析"]),
        ("game_score", "游戏音乐", "optional", ["可规划循环与状态层；未连接游戏引擎"]),
        ("functional_music", "功能音乐", "optional", ["只能提出使用目标方案；真实长期聆听效果需人工验证"]),
        ("remix_arrangement", "Remix / 改编", "optional", ["可接收带权利声明的参考音频并做物理分析；未开放翻唱、stems 分离或语义听评"]),
        ("experimental_sound", "实验声音", "optional", ["当前为文字材料与结构方案"]),
    ]
    modes = []
    for mode_id, label, vocal_support, constraints in definitions:
        outputs = [*common_outputs]
        if mode_id == "vocal_song":
            outputs.extend(["song_plan", "vocal_design", "complete_lyrics"])
        modes.append(
            CreationModeCapability(
                id=mode_id,
                label=label,
                vocal_support=vocal_support,
                planned_outputs=outputs,
                constraints=constraints,
            )
        )
    return CapabilitiesResponse(
        input_modalities=[
            "text",
            "document_text",
            "image_file_metadata",
            "image_semantics_via_minimax_m3",
            "audio_reference_physical_analysis",
        ],
        agent_output_boundary="MINIMAX_M3_PRIMARY_WITH_DEEPSEEK_STAGE_FALLBACK_AND_ATTRIBUTED_SOURCE_EVIDENCE",
        audio_understanding="PHYSICAL_AND_HUMAN_EVIDENCE_ONLY",
        music_generation="AUTO_ROUTED_ELEVEN_MINIMAX_MUREKA_STABLE_AUDIO_SUNOAPI_ORG",
        modes=modes,
    )


@app.get(
    "/api/music-model-passports",
    response_model=MusicModelPassportRegistry,
)
def get_music_model_passports() -> MusicModelPassportRegistry:
    return music_model_passport_registry()


@app.get("/api/audio-review/capabilities", response_model=list[AudioReviewCapability])
def get_audio_review_capabilities() -> list[AudioReviewCapability]:
    return audio_review_capabilities()


def _public_agent_runtime(availability: str) -> str:
    """Do not equate an installed SDK plus stored credential with live provider access."""

    return "CONFIGURED_UNVERIFIED" if availability == "READY" else availability


def _deepseek_status() -> ProviderStatus:
    return ProviderStatus(
        provider="deepseek",
        configured=deepseek_engine.credentials_available(),
        runtime_status=_public_agent_runtime(deepseek_engine.availability()),
        model=deepseek_engine.model,
        base_url=deepseek_engine.base_url,
        storage=CREDENTIAL_STORAGE,
        verification_boundary=(
            "DeepSeek has no standalone read-only account check in this app. This "
            "status only reports that the current SDK and credential are configured; "
            "successful project Runs remain separate delivery evidence."
        ),
    )


def _minimax_m3_status() -> ProviderStatus:
    return ProviderStatus(
        provider="minimax_m3",
        configured=minimax_m3_engine.credentials_available(),
        runtime_status=_public_agent_runtime(minimax_m3_engine.availability()),
        model=minimax_m3_engine.model,
        base_url=minimax_m3_engine.base_url,
        storage=CREDENTIAL_STORAGE,
        verification_boundary=(
            "MiniMax-M3 is the primary creative language model and the image-source analyzer. "
            "This app has no independent zero-cost account verification for it; configured status "
            "does not prove a live model response, musical judgment, audio understanding, or billing."
        ),
    )


def _eleven_status() -> ProviderStatus:
    adapter = service.eleven_music_adapter
    credential = adapter.api_key()
    configured = bool(credential)
    verification = (
        service.provider_verification("eleven_music", credential) if configured else None
    )
    runtime_status = (
        "CREDENTIAL_VERIFIED"
        if verification is not None
        else "CONFIGURED_UNVERIFIED"
        if configured
        else "CREDENTIAL_MISSING"
    )
    return ProviderStatus(
        provider="eleven_music",
        configured=configured,
        runtime_status=runtime_status,
        model=ELEVEN_MUSIC_MODEL_ID,
        base_url=adapter.base_url,
        storage=CREDENTIAL_STORAGE,
        last_verified_at=verification.verified_at if verification else None,
        subscription_tier=verification.tier if verification else None,
        subscription_status=verification.status if verification else None,
        verification_boundary=(
            verification.boundary
            if verification
            else (
                "No unexpired read-only verification evidence matches the current "
                "credential. Startup did not contact ElevenLabs. Music scope, remaining "
                "quota, output quality, and actual billing are unverified."
            )
        ),
    )


def _minimax_status() -> ProviderStatus:
    adapter = service.minimax_music_adapter
    credential = adapter.api_key()
    configured = bool(credential)
    verification = (
        service.provider_verification("minimax_music", credential) if configured else None
    )
    runtime_status = (
        "CREDENTIAL_VERIFIED"
        if verification is not None
        else "CONFIGURED_UNVERIFIED"
        if configured
        else "CREDENTIAL_MISSING"
    )
    return ProviderStatus(
        provider="minimax_music",
        configured=configured,
        runtime_status=runtime_status,
        model=MINIMAX_DEFAULT_MODEL_ID,
        base_url=adapter.base_url,
        storage=CREDENTIAL_STORAGE,
        last_verified_at=verification.verified_at if verification else None,
        subscription_tier="Token Plan" if verification else None,
        subscription_status="credential_verified" if verification else None,
        verification_boundary=(
            verification.boundary
            if verification
            else (
                "No unexpired read-only verification evidence matches the current "
                "Subscription Key. Startup did not contact MiniMax. No generation was "
                "submitted; allowance, points fallback, Music entitlement, output quality, "
                "and actual deduction are unverified."
            )
        ),
    )


def _mureka_status() -> ProviderStatus:
    adapter = service.mureka_music_adapter
    credential = adapter.api_key()
    configured = bool(credential)
    verification = (
        service.provider_verification("mureka_music", credential) if configured else None
    )
    runtime_status = (
        "CREDENTIAL_VERIFIED"
        if verification is not None
        else "CONFIGURED_UNVERIFIED"
        if configured
        else "CREDENTIAL_MISSING"
    )
    return ProviderStatus(
        provider="mureka_music",
        configured=configured,
        runtime_status=runtime_status,
        model=MUREKA_MODEL_ID,
        base_url=adapter.base_url,
        storage=CREDENTIAL_STORAGE,
        last_verified_at=verification.verified_at if verification else None,
        subscription_status=verification.status if verification else None,
        verification_boundary=(
            verification.boundary
            if verification
            else (
                "No unexpired read-only billing verification evidence matches the current "
                "API key. Startup did not contact Mureka. This status does not erase "
                "separately stored VERIFIED Jobs or Takes; no new task was submitted."
            )
        ),
    )


def _stable_audio_status() -> ProviderStatus:
    adapter = service.stable_audio_adapter
    credential = adapter.api_key()
    configured = bool(credential)
    verification = (
        service.provider_verification("stable_audio", credential) if configured else None
    )
    runtime_status = (
        "CREDENTIAL_VERIFIED"
        if verification is not None
        else "CONFIGURED_UNVERIFIED"
        if configured
        else "CREDENTIAL_MISSING"
    )
    return ProviderStatus(
        provider="stable_audio",
        configured=configured,
        runtime_status=runtime_status,
        model=STABLE_AUDIO_MODEL_ID,
        base_url=adapter.base_url,
        storage=CREDENTIAL_STORAGE,
        last_verified_at=verification.verified_at if verification else None,
        subscription_status=verification.status if verification else None,
        verification_boundary=(
            verification.boundary
            if verification
            else (
                "No unexpired read-only balance verification evidence matches the current "
                "Stability key. Startup did not contact Stability AI. No audio request was "
                "submitted and no credits were reserved."
            )
        ),
    )


def _sunoapi_status() -> ProviderStatus:
    """Describe the independent third-party service without implying Suno affiliation."""

    adapter = service.sunoapi_adapter
    credential = adapter.api_key()
    configured = bool(credential)
    verification = (
        service.provider_verification("sunoapi_org", credential) if configured else None
    )
    runtime_status = (
        "CREDENTIAL_VERIFIED"
        if verification is not None
        else "CONFIGURED_UNVERIFIED"
        if configured
        else "CREDENTIAL_MISSING"
    )
    return ProviderStatus(
        provider="sunoapi_org",
        configured=configured,
        runtime_status=runtime_status,
        model="V5.5（新任务）",
        base_url=adapter.base_url,
        storage=CREDENTIAL_STORAGE,
        last_verified_at=verification.verified_at if verification else None,
        subscription_status=verification.status if verification else None,
        available_credits=verification.available_credits if verification else None,
        verification_boundary=(
            verification.boundary
            if verification
            else (
                "No unexpired read-only credit verification evidence matches the current "
                "SunoAPI.org third-party key. Startup did not contact the provider. No "
                "music request was submitted, no credits were reserved, and output quality "
                "is unverified."
            )
        ),
    )
@app.get("/api/providers", response_model=list[ProviderStatus])
def list_providers() -> list[ProviderStatus]:
    return [
        _minimax_m3_status(),
        _deepseek_status(),
        _eleven_status(),
        _minimax_status(),
        _mureka_status(),
        _stable_audio_status(),
        _sunoapi_status(),
    ]


@app.put("/api/providers/minimax_m3/credential", response_model=ProviderStatus)
def configure_minimax_m3_credential(request: ProviderCredentialRequest) -> ProviderStatus:
    try:
        minimax_m3_credential_store.set(request.api_key.get_secret_value())
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _minimax_m3_status()


@app.put("/api/providers/deepseek/credential", response_model=ProviderStatus)
def configure_deepseek_credential(request: ProviderCredentialRequest) -> ProviderStatus:
    try:
        credential_store.set(request.api_key.get_secret_value())
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _deepseek_status()


@app.put("/api/providers/eleven_music/credential", response_model=ProviderStatus)
def configure_eleven_music_credential(
    request: ProviderCredentialRequest,
) -> ProviderStatus:
    try:
        service.eleven_music_adapter.credential_store.set(
            request.api_key.get_secret_value()
        )
        service.reset_eleven_music_verification()
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _eleven_status()


@app.post(
    "/api/providers/eleven_music/verify",
    response_model=ProviderVerification,
)
async def verify_eleven_music_credential() -> ProviderVerification:
    try:
        verification = await service.verify_eleven_music_provider()
    except ElevenMusicError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    return ProviderVerification(
        subscription_tier=verification.tier,
        subscription_status=verification.status,
        verified_at=verification.verified_at,
        boundary=verification.boundary,
    )


@app.put("/api/providers/minimax_music/credential", response_model=ProviderStatus)
def configure_minimax_music_credential(
    request: ProviderCredentialRequest,
) -> ProviderStatus:
    try:
        service.minimax_music_adapter.credential_store.set(
            request.api_key.get_secret_value()
        )
        service.reset_minimax_music_verification()
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _minimax_status()


@app.post(
    "/api/providers/minimax_music/verify",
    response_model=ProviderVerification,
)
async def verify_minimax_music_credential() -> ProviderVerification:
    try:
        verification = await service.verify_minimax_music_provider()
    except MiniMaxMusicError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    return ProviderVerification(
        provider="minimax_music",
        subscription_tier="Token Plan",
        subscription_status="credential_verified",
        verified_at=verification.verified_at,
        boundary=verification.boundary,
    )


@app.put("/api/providers/mureka_music/credential", response_model=ProviderStatus)
def configure_mureka_music_credential(
    request: ProviderCredentialRequest,
) -> ProviderStatus:
    try:
        service.mureka_music_adapter.credential_store.set(
            request.api_key.get_secret_value()
        )
        service.reset_mureka_music_verification()
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _mureka_status()


@app.post(
    "/api/providers/mureka_music/verify",
    response_model=ProviderVerification,
)
async def verify_mureka_music_credential() -> ProviderVerification:
    try:
        verification = await service.verify_mureka_music_provider()
    except MurekaMusicError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    return ProviderVerification(
        provider="mureka_music",
        subscription_status=verification.status,
        verified_at=verification.verified_at,
        boundary=verification.boundary,
    )


@app.put("/api/providers/stable_audio/credential", response_model=ProviderStatus)
def configure_stable_audio_credential(
    request: ProviderCredentialRequest,
) -> ProviderStatus:
    try:
        service.stable_audio_adapter.credential_store.set(
            request.api_key.get_secret_value()
        )
        service.reset_stable_audio_verification()
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _stable_audio_status()


@app.post(
    "/api/providers/stable_audio/verify",
    response_model=ProviderVerification,
)
async def verify_stable_audio_credential() -> ProviderVerification:
    try:
        verification = await service.verify_stable_audio_provider()
    except StableAudioError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    return ProviderVerification(
        provider="stable_audio",
        subscription_status=verification.status,
        verified_at=verification.verified_at,
        boundary=verification.boundary,
    )


@app.put("/api/providers/sunoapi_org/credential", response_model=ProviderStatus)
def configure_sunoapi_credential(
    request: ProviderCredentialRequest,
) -> ProviderStatus:
    try:
        service.sunoapi_adapter.credential_store.set(request.api_key.get_secret_value())
        service.reset_sunoapi_verification()
    except CredentialStoreError as exc:
        raise _credential_storage_error(exc) from exc
    return _sunoapi_status()


@app.post(
    "/api/providers/sunoapi_org/verify",
    response_model=ProviderVerification,
)
async def verify_sunoapi_credential() -> ProviderVerification:
    """Read the current third-party credit balance; never submit music here."""

    try:
        verification = await service.verify_sunoapi_provider()
    except SunoApiError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    return ProviderVerification(
        provider="sunoapi_org",
        subscription_status=verification.status,
        available_credits=verification.available_credits,
        verified_at=verification.verified_at,
        boundary=verification.boundary,
    )


@app.get("/api/projects", response_model=list[CreativeProject])
def list_projects() -> list[CreativeProject]:
    try:
        return service.list_projects()
    except RepositoryDataError as exc:
        raise HTTPException(status_code=500, detail="Local project data failed validation") from exc


@app.get("/api/projects/summaries", response_model=list[ProjectSummary])
def list_project_summaries() -> list[ProjectSummary]:
    try:
        return service.list_project_summaries()
    except RepositoryDataError as exc:
        raise HTTPException(status_code=500, detail="Local project data failed validation") from exc


@app.get("/api/brain/profile", response_model=PersonalTasteProfile)
def get_personal_taste_profile() -> PersonalTasteProfile:
    try:
        return service.personal_taste_profile()
    except RepositoryDataError as exc:
        raise HTTPException(status_code=500, detail="Local project data failed validation") from exc


@app.put(
    "/api/brain/signals/{signal_id}",
    response_model=PersonalTasteProfile,
)
def update_personal_taste_signal(
    signal_id: str,
    request: UpdatePersonalTasteSignalRequest,
) -> PersonalTasteProfile:
    try:
        return service.update_personal_taste_signal(signal_id, request)
    except PersonalTasteSignalNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Taste signal not found") from exc


@app.get("/api/projects/trash", response_model=list[TrashEntry])
def list_trashed_projects() -> list[TrashEntry]:
    return service.list_trash()


@app.delete("/api/projects/trash", response_model=list[DeletePreview])
def clear_trashed_projects() -> list[DeletePreview]:
    try:
        return service.clear_trash()
    except ProjectTrashConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/projects/{project_id}/delete-preview", response_model=DeletePreview)
def get_project_delete_preview(project_id: str) -> DeletePreview:
    try:
        return service.delete_preview(project_id)
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post("/api/projects/{project_id}/trash", response_model=TrashEntry)
def trash_project(project_id: str) -> TrashEntry:
    try:
        return service.trash_project(project_id)
    except ProjectTrashConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post("/api/projects/trash/{project_id}/restore", response_model=CreativeProject)
def restore_project(project_id: str) -> CreativeProject:
    try:
        return service.restore_project(project_id)
    except ProjectTrashConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.delete("/api/projects/trash/{project_id}", response_model=DeletePreview)
def purge_project(project_id: str) -> DeletePreview:
    try:
        return service.purge_project(project_id)
    except ProjectTrashConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects",
    response_model=CreativeProject,
    status_code=status.HTTP_201_CREATED,
)
def create_project(request: CreateProjectRequest) -> CreativeProject:
    return service.create_project(request)


@app.get("/api/projects/{project_id}", response_model=CreativeProject)
def get_project(project_id: str) -> CreativeProject:
    try:
        return service.get_project(project_id)
    except InvalidProjectIdError as exc:
        raise HTTPException(status_code=400, detail="Invalid project id") from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except RepositoryDataError as exc:
        raise HTTPException(status_code=500, detail="Local project data failed validation") from exc


@app.patch("/api/projects/{project_id}", response_model=CreativeProject)
def update_project(project_id: str, request: UpdateProjectRequest) -> CreativeProject:
    try:
        return service.update_project(project_id, request)
    except ProjectRevisionConflictError as exc:
        raise HTTPException(status_code=409, detail="Project revision changed; reload before saving") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/sources",
    response_model=CreativeSourceAsset,
    status_code=status.HTTP_201_CREATED,
)
async def add_project_source(
    project_id: str,
    creative_use: CreativeSourceUse = Form(default="spark"),
    fidelity: CreativeSourceFidelity = Form(default="open_interpretation"),
    user_note: str | None = Form(default=None, max_length=1200),
    file: UploadFile = File(...),
) -> CreativeSourceAsset:
    content = await file.read(MAX_SOURCE_BYTES + 1)
    try:
        return service.add_source_asset(
            project_id,
            filename=file.filename or "source.bin",
            content=content,
            media_type=file.content_type,
            creative_use=creative_use,
            fidelity=fidelity,
            user_note=user_note,
        )
    except DuplicateSourceAssetError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SourceAssetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ProjectRevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/audio-sources",
    response_model=CreativeSourceAsset,
    status_code=status.HTTP_201_CREATED,
)
async def add_project_audio_source(
    project_id: str,
    rights_basis: AudioSourceRightsBasis = Form(...),
    borrow_intent: str = Form(..., min_length=3, max_length=1200),
    avoid_intent: str | None = Form(default=None, max_length=1200),
    user_note: str | None = Form(default=None, max_length=1200),
    file: UploadFile = File(...),
) -> CreativeSourceAsset:
    content = await file.read(MAX_REFERENCE_AUDIO_BYTES + 1)
    try:
        return service.add_reference_audio_source(
            project_id,
            filename=file.filename or "reference-audio.bin",
            content=content,
            rights_basis=rights_basis,
            borrow_intent=borrow_intent,
            avoid_intent=avoid_intent,
            user_note=user_note,
        )
    except DuplicateSourceAssetError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ReferenceAudioError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ProjectRevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.patch(
    "/api/projects/{project_id}/sources/{asset_id}",
    response_model=CreativeSourceAsset,
)
def update_project_source(
    project_id: str,
    asset_id: str,
    request: UpdateCreativeSourceRequest,
) -> CreativeSourceAsset:
    try:
        return service.update_source_asset(project_id, asset_id, request)
    except ProjectRevisionConflictError as exc:
        raise HTTPException(status_code=409, detail="Project revision changed; reload before saving") from exc
    except SourceAssetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative source not found") from exc
    except (SourceAssetError, ReferenceAudioError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/sources/{asset_id}/analysis",
    response_model=CreativeSourceAsset,
)
async def analyze_project_source(
    project_id: str,
    asset_id: str,
    request: AnalyzeCreativeSourceRequest,
) -> CreativeSourceAsset:
    try:
        return await service.analyze_source_asset(project_id, asset_id, request)
    except ProjectRevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SourceAssetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative source not found") from exc
    except SourceAnalysisConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (MiniMaxM3Error, MiniMaxVisionError) as exc:
        raise HTTPException(
            status_code=503 if exc.code == "CREDENTIAL_MISSING" or exc.retryable else 502,
            detail={"code": exc.code, "reason": str(exc), "trace_id": exc.trace_id},
        ) from exc
    except (SourceAssetUnavailableError, ReferenceAudioUnavailableError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.get("/api/projects/{project_id}/sources/{asset_id}/content")
def get_project_source_content(project_id: str, asset_id: str) -> Response:
    try:
        asset, content = service.read_source_asset(project_id, asset_id)
    except SourceAssetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative source not found") from exc
    except (SourceAssetUnavailableError, ReferenceAudioUnavailableError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    preview_inline = asset.kind in {"image", "audio"}
    return Response(
        content=content,
        media_type=(
            _safe_audio_media_type(asset.media_type)
            if asset.kind == "audio"
            else asset.media_type
            if preview_inline
            else "application/octet-stream"
        ),
        headers={
            "Content-Disposition": _audio_content_disposition(
                asset.filename,
                download=not preview_inline,
            ),
            "Cache-Control": "private, no-store",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post(
    "/api/projects/{project_id}/runs/preflight",
    response_model=DirectionRunPreflight,
)
def preview_run(
    project_id: str,
    request: RunPreflightRequest,
) -> DirectionRunPreflight:
    try:
        return service.preview_run(project_id, request)
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


async def _execute_run_task(project_id: str, run_id: str) -> DirectionRun:
    emit_event(
        "agent_run.started",
        project_id=project_id,
        run_id=run_id,
        operation="agent.execute",
    )
    try:
        run = await service.execute_run(project_id, run_id)
    except Exception as exc:
        emit_event(
            "agent_run.failed",
            level=logging.ERROR,
            project_id=project_id,
            run_id=run_id,
            error_type=type(exc).__name__,
            operation="agent.execute",
        )
        raise
    emit_event(
        "agent_run.finished",
        project_id=project_id,
        run_id=run_id,
        state=run.status,
        operation="agent.execute",
    )
    return run


@app.post(
    "/api/projects/{project_id}/runs",
    response_model=DirectionRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_run(project_id: str, request: StartRunRequest) -> DirectionRun:
    if request.engine != "heuristic" and request.preflight is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_REQUIRED",
                "reason": "启动文字 Agent 前必须先查看并确认当前零费用预检。",
            },
        )
    try:
        run = service.create_run(project_id, request)
    except AgentEngineUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "AGENT_ENGINE_UNAVAILABLE", "reason": str(exc)},
        ) from exc
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunPreflightConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_CONFLICT",
                "reason": "预检已过期，或项目、素材、模型与预算发生了变化；请重新创建零费用预检。",
                "diagnostic": str(exc),
            },
        ) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    task = asyncio.create_task(_execute_run_task(project_id, run.id))
    _run_tasks[run.id] = task
    task.add_done_callback(lambda _: _run_tasks.pop(run.id, None))
    return run


@app.post(
    "/api/projects/{project_id}/search-rounds",
    response_model=CreativeSearchRound,
    status_code=status.HTTP_201_CREATED,
)
def create_search_round(
    project_id: str,
    request: CreateSearchRoundRequest,
) -> CreativeSearchRound:
    """Freeze and persist a bounded four-direction text search without running it."""

    try:
        return service.create_search_round(project_id, request)
    except AgentEngineUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "AGENT_ENGINE_UNAVAILABLE", "reason": str(exc)},
        ) from exc
    except SearchRoundConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.get(
    "/api/search-rounds/{round_id}",
    response_model=CreativeSearchRound,
)
def get_search_round(round_id: str) -> CreativeSearchRound:
    try:
        return service.get_search_round(round_id)
    except SearchRoundNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative Search round not found") from exc


def _start_search_task(search_round: CreativeSearchRound) -> CreativeSearchRound:
    if search_round.status not in {"READY", "PARTIAL"}:
        raise HTTPException(
            status_code=409,
            detail=f"search round is {search_round.status}",
        )
    existing = _search_tasks.get(search_round.id)
    if existing is not None and not existing.done():
        raise HTTPException(status_code=409, detail="Creative Search round is already running")
    search_round = service.get_search_round(search_round.id)
    search_engine = service.agent_engines[search_round.engine]
    if search_engine.availability() not in {"READY", "TEST_RUNNER"}:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "AGENT_ENGINE_UNAVAILABLE",
                "reason": search_engine.availability(),
            },
        )
    task = asyncio.create_task(
        service.execute_search_round(search_round.project_id, search_round.id)
    )
    _search_tasks[search_round.id] = task
    task.add_done_callback(lambda _: _search_tasks.pop(search_round.id, None))
    return search_round


@app.post(
    "/api/search-rounds/{round_id}/execute",
    response_model=CreativeSearchRound,
    status_code=status.HTTP_202_ACCEPTED,
)
async def execute_search_round(round_id: str) -> CreativeSearchRound:
    try:
        return _start_search_task(service.get_search_round(round_id))
    except SearchRoundNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative Search round not found") from exc


@app.post(
    "/api/search-rounds/{round_id}/resume",
    response_model=CreativeSearchRound,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_search_round(round_id: str) -> CreativeSearchRound:
    return await execute_search_round(round_id)


@app.post(
    "/api/search-rounds/{round_id}/cancel",
    response_model=CreativeSearchRound,
)
async def cancel_search_round(round_id: str) -> CreativeSearchRound:
    try:
        task = _search_tasks.get(round_id)
        if task is not None and not task.done():
            task.cancel()
        return service.cancel_search_round(round_id)
    except SearchRoundNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative Search round not found") from exc


@app.post(
    "/api/projects/{project_id}/runs/{run_id}/revisions/preflight",
    response_model=DirectionRunPreflight,
)
def preview_run_revision(
    project_id: str,
    run_id: str,
    request: RunRevisionPreflightRequest,
) -> DirectionRunPreflight:
    try:
        return service.preview_run_revision(project_id, run_id, request)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Parent run not found") from exc
    except (RunConflictError, InvalidRunStateError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/runs/{run_id}/revisions",
    response_model=DirectionRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_run_revision(
    project_id: str,
    run_id: str,
    request: CreateRunRevisionRequest,
) -> DirectionRun:
    """Queue a text-only creative-Agent revision from persisted review evidence."""

    if request.preflight is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_REQUIRED",
                "reason": "建立 Critic 优化版本前必须先查看并确认当前零费用预检。",
            },
        )

    try:
        revision = service.create_run_revision(project_id, run_id, request)
    except AgentEngineUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "AGENT_ENGINE_UNAVAILABLE", "reason": str(exc)},
        ) from exc
    except (RunConflictError, InvalidRunStateError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunPreflightConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_CONFLICT",
                "reason": "优化预检已过期，或 Critic 建议、补充意图、模型与预算发生了变化；请重新预检。",
                "diagnostic": str(exc),
            },
        ) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Parent run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    task = asyncio.create_task(_execute_run_task(project_id, revision.id))
    _run_tasks[revision.id] = task
    task.add_done_callback(lambda _: _run_tasks.pop(revision.id, None))
    return revision


@app.post(
    "/api/projects/{project_id}/runs/{run_id}/user-revisions/preflight",
    response_model=DirectionRunPreflight,
)
def preview_user_revision(
    project_id: str,
    run_id: str,
    request: UserRevisionPreflightRequest,
) -> DirectionRunPreflight:
    """Freeze a user-led plan change without requiring a Critic or creating a Run."""

    try:
        return service.preview_user_revision(project_id, run_id, request)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Parent run not found") from exc
    except (RunConflictError, InvalidRunStateError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/runs/{run_id}/user-revisions",
    response_model=DirectionRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_user_revision(
    project_id: str,
    run_id: str,
    request: CreateUserRevisionRequest,
) -> DirectionRun:
    """Queue a user-owned new plan version; it never submits music generation."""

    if request.preflight is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_REQUIRED",
                "reason": "制作新方案前需要先核对当前零费用预检。",
            },
        )
    try:
        revision = service.create_user_revision(project_id, run_id, request)
    except AgentEngineUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "AGENT_ENGINE_UNAVAILABLE", "reason": str(exc)},
        ) from exc
    except (RunConflictError, InvalidRunStateError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunPreflightConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_CONFLICT",
                "reason": "方案修改预检已过期，或当前方案、修改内容、模型或预算已变化；请重新预检。",
                "diagnostic": str(exc),
            },
        ) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Parent run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    task = asyncio.create_task(_execute_run_task(project_id, revision.id))
    _run_tasks[revision.id] = task
    task.add_done_callback(lambda _: _run_tasks.pop(revision.id, None))
    return revision


@app.get(
    "/api/takes/{take_id}/feedback-proposal",
    response_model=TakeFeedbackProposal,
)
def get_take_feedback_proposal(take_id: str) -> TakeFeedbackProposal:
    """Return mutually exclusive, zero-call experiments from one saved evaluation."""

    try:
        return service.get_take_feedback_proposal(take_id)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except TakeFeedbackContractError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc


@app.post(
    "/api/takes/{take_id}/feedback-revisions/preflight",
    response_model=DirectionRunPreflight,
)
def preview_take_feedback_revision(
    take_id: str,
    request: TakeFeedbackRevisionPreflightRequest,
) -> DirectionRunPreflight:
    try:
        return service.preview_take_feedback_revision(
            take_id,
            request.selection,
            model=request.model,
            max_total_tokens=request.max_total_tokens,
        )
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except (TakeFeedbackContractError, InvalidRunStateError) as exc:
        detail = (
            {"code": exc.code, "reason": str(exc)}
            if isinstance(exc, TakeFeedbackContractError)
            else str(exc)
        )
        raise HTTPException(status_code=409, detail=detail) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/takes/{take_id}/feedback-revisions",
    response_model=DirectionRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_take_feedback_revision(
    take_id: str,
    request: CreateTakeFeedbackRevisionRequest,
) -> DirectionRun:
    if request.preflight is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_REQUIRED",
                "reason": "把试听评价变成下一版前，必须先查看并确认零费用文字 Agent 预检。",
            },
        )
    try:
        revision = service.create_take_feedback_revision(
            take_id,
            request.selection,
            model=request.model,
            max_total_tokens=request.max_total_tokens,
            preflight=request.preflight,
        )
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except AgentEngineUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "AGENT_ENGINE_UNAVAILABLE", "reason": str(exc)},
        ) from exc
    except RunPreflightConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "RUN_PREFLIGHT_CONFLICT",
                "reason": "试听评价、实验选择、模型或预算已变化；请重新创建零费用预检。",
                "diagnostic": str(exc),
            },
        ) from exc
    except (TakeFeedbackContractError, RunConflictError, InvalidRunStateError) as exc:
        detail = (
            {"code": exc.code, "reason": str(exc)}
            if isinstance(exc, TakeFeedbackContractError)
            else str(exc)
        )
        raise HTTPException(status_code=409, detail=detail) from exc

    task = asyncio.create_task(_execute_run_task(revision.project_id, revision.id))
    _run_tasks[revision.id] = task
    task.add_done_callback(lambda _: _run_tasks.pop(revision.id, None))
    return revision


@app.get("/api/projects/{project_id}/runs", response_model=list[DirectionRun])
def list_runs(project_id: str) -> list[DirectionRun]:
    try:
        return service.list_runs(project_id)
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/runs/{run_id}/lyrics-translation",
    response_model=LyricTranslationArtifact,
)
async def create_lyrics_translation(
    project_id: str,
    run_id: str,
) -> LyricTranslationArtifact:
    try:
        return await service.create_lyrics_translation(project_id, run_id)
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="没有找到这个方案版本。") from exc
    except (LyricsTranslationContractError, InvalidRunStateError) as exc:
        code = getattr(exc, "code", "LYRICS_TRANSLATION_NOT_READY")
        raise HTTPException(
            status_code=409,
            detail={"code": code, "reason": str(exc)},
        ) from exc
    except LyricsTranslationUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except LyricsTranslationError as exc:
        raise HTTPException(
            status_code=502,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc


@app.get("/api/runs/{run_id}", response_model=DirectionRun)
def get_run(run_id: str) -> DirectionRun:
    try:
        return service.get_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.get("/api/runs/{run_id}/recovery", response_model=RunRecovery)
def get_run_recovery(run_id: str) -> RunRecovery:
    try:
        return service.get_run_recovery(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.get("/api/runs/{run_id}/quality-review", response_model=RunQualityReview)
def get_run_quality_review(run_id: str) -> RunQualityReview:
    try:
        return service.get_run_quality_review(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except InvalidRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/cancel", response_model=DirectionRun)
def cancel_run(run_id: str) -> DirectionRun:
    try:
        run = service.get_run(run_id)
        task = _run_tasks.get(run_id)
        if task and not task.done():
            task.cancel()
        return service.cancel_run(run.project_id, run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.post(
    "/api/runs/{run_id}/resume",
    response_model=DirectionRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_run(run_id: str) -> DirectionRun:
    try:
        current = service.get_run(run_id)
        queued = service.resume_run(current.project_id, run_id)
        task = asyncio.create_task(_execute_run_task(current.project_id, run_id))
        _run_tasks[run_id] = task
        task.add_done_callback(lambda _: _run_tasks.pop(run_id, None))
        return queued
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (RunConflictError, InvalidRunStateError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/revalidate", response_model=DirectionRun)
def revalidate_run(run_id: str) -> DirectionRun:
    try:
        return service.revalidate_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except InvalidRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.put("/api/projects/{project_id}/selection", response_model=CreativeProject)
def select_run(project_id: str, request: SelectRunRequest) -> CreativeProject:
    try:
        return service.select_run(project_id, request)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except InvalidRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.get("/api/runs/{run_id}/export")
def export_run(
    run_id: str,
    format_name: str = Query(default="json", alias="format", pattern="^(json|md)$"),
) -> Response:
    try:
        content, media_type, filename = service.export_run(run_id, format_name)
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="music-direction{Path(filename).suffix}"; '
                    f"filename*=UTF-8''{quote(filename, safe='')}"
                )
            },
        )
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except InvalidRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/generation-projection",
    response_model=GenerationProjectionPreview,
)
def preview_generation_projection(
    project_id: str,
    request: GenerationProjectionRequest,
) -> GenerationProjectionPreview:
    try:
        return service.preview_generation_projection(project_id, request)
    except GenerationPreflightError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/generation/preview",
    response_model=AutonomousGenerationPreview,
)
def preview_autonomous_generation(
    project_id: str,
    request: AutonomousGenerationPreviewRequest,
) -> AutonomousGenerationPreview:
    """Select and price the exact route without writing or contacting a provider."""

    try:
        return service.preview_autonomous_generation(project_id, request)
    except GenerationPreflightError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "GENERATION_PROVIDER_CREDENTIAL_MISSING", "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/generation/batch/preview",
    response_model=GenerationBatchPreview,
)
def preview_generation_batch(
    project_id: str,
    request: GenerationBatchPreviewRequest,
) -> GenerationBatchPreview:
    """Preview one selected route or all compatible routes without provider I/O."""

    try:
        return service.preview_generation_batch(project_id, request)
    except GenerationPreflightError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "GENERATION_PROVIDER_CREDENTIAL_MISSING", "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


async def _execute_generation_batch(
    project_id: str,
    batch_id: str,
    continuation_authorization_id: str | None = None,
) -> None:
    emit_event(
        "generation_batch.started",
        project_id=project_id,
        batch_id=batch_id,
        operation="generation.execute",
    )
    try:
        await service.execute_generation_batch(
            project_id,
            batch_id,
            continuation_authorization_id=continuation_authorization_id,
        )
    except GenerationProviderUnavailableError:
        emit_event(
            "generation_batch.paused",
            level=logging.WARNING,
            project_id=project_id,
            batch_id=batch_id,
            state="PROVIDER_CONNECTION_UNAVAILABLE",
            operation="generation.execute",
        )
        service.pause_generation_batch(
            project_id,
            batch_id,
            code="PROVIDER_CONNECTION_UNAVAILABLE",
            message=(
                "某个剩余音乐服务当前不可用；尚未提交的任务已经保留。"
                "检查连接后，可以从这里继续。"
            ),
        )
    except (
        GenerationJobConflictError,
        GenerationPreflightError,
        GenerationReconciliationError,
    ):
        emit_event(
            "generation_batch.paused",
            level=logging.WARNING,
            project_id=project_id,
            batch_id=batch_id,
            state="BATCH_EXECUTION_PAUSED",
            operation="generation.execute",
        )
        service.pause_generation_batch(
            project_id,
            batch_id,
            code="BATCH_EXECUTION_PAUSED",
            message=(
                "生成条件在执行前发生变化；已经完成的版本会保留，"
                "尚未提交的任务没有扣费。请重新检查后继续。"
            ),
        )
    except Exception:
        emit_event(
            "generation_batch.failed",
            level=logging.ERROR,
            project_id=project_id,
            batch_id=batch_id,
            error_type="UnhandledGenerationBatchError",
            operation="generation.execute",
        )
        logger.exception(
            "generation batch worker stopped project_id=%s batch_id=%s",
            project_id,
            batch_id,
        )
        service.pause_generation_batch(
            project_id,
            batch_id,
            code="BATCH_WORKER_INTERRUPTED",
            message=(
                "生成流程暂时中断；已经完成的版本会保留，尚未提交的任务"
                "没有扣费。可以稍后继续。"
            ),
        )
    finally:
        _generation_batch_tasks.pop(batch_id, None)
        try:
            batch = service.refresh_generation_batch_status(project_id, batch_id)
            emit_event(
                "generation_batch.finished",
                project_id=project_id,
                batch_id=batch_id,
                state=batch.status,
                operation="generation.execute",
            )
        except Exception:
            logger.exception(
                "generation batch status refresh failed project_id=%s batch_id=%s",
                project_id,
                batch_id,
            )


def _schedule_generation_batch(
    project_id: str,
    batch_id: str,
    *,
    continuation_authorization_id: str | None = None,
) -> GenerationBatch:
    current = _generation_batch_tasks.get(batch_id)
    if current is not None and not current.done():
        return service.refresh_generation_batch_status(project_id, batch_id)
    batch, should_start = service.start_generation_batch_execution(
        project_id,
        batch_id,
        continuation_authorization_id=continuation_authorization_id,
    )
    if not should_start:
        return batch
    task = asyncio.create_task(
        _execute_generation_batch(
            project_id,
            batch_id,
            continuation_authorization_id,
        )
    )
    _generation_batch_tasks[batch_id] = task
    return batch


@app.post(
    "/api/projects/{project_id}/generation/batch/confirm",
    response_model=GenerationBatch,
    status_code=status.HTTP_202_ACCEPTED,
)
async def confirm_generation_batch(
    project_id: str,
    request: ConfirmGenerationBatchRequest,
) -> GenerationBatch:
    """Authorize one idempotent batch and execute each frozen route once."""

    if not request.authorize or not request.rights_attested:
        raise HTTPException(status_code=422, detail="请先完成权利确认")
    try:
        batch, _ = service.create_generation_batch(project_id, request)
        service.validate_generation_batch_resume(
            project_id,
            batch.id,
            expected_batch_preview_sha256=batch.batch_preview_sha256,
        )
        return _schedule_generation_batch(project_id, batch.id)
    except GenerationPreflightError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "GENERATION_PROVIDER_CREDENTIAL_MISSING", "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/generation/batches/{batch_id}/resume",
    response_model=GenerationBatch,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_generation_batch(
    project_id: str,
    batch_id: str,
    request: ResumeGenerationBatchRequest,
) -> GenerationBatch:
    """Continue only never-submitted jobs from one persisted authorization."""

    if not request.authorize:
        raise HTTPException(status_code=422, detail="请确认继续完成剩余生成任务")
    try:
        if request.continue_after_unknown:
            authorization = service.authorize_generation_batch_continuation(
                project_id,
                batch_id,
                request,
            )
            return _schedule_generation_batch(
                project_id,
                batch_id,
                continuation_authorization_id=authorization.id,
            )
        batch = service.validate_generation_batch_resume(
            project_id,
            batch_id,
            expected_batch_preview_sha256=request.expected_batch_preview_sha256,
        )
        return _schedule_generation_batch(project_id, batch.id)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation batch not found") from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "GENERATION_PROVIDER_CREDENTIAL_MISSING", "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.put(
    "/api/projects/{project_id}/generation/batches/{batch_id}/selection",
    response_model=GenerationBatch,
)
def select_generation_batch_take(
    project_id: str,
    batch_id: str,
    request: SelectGenerationBatchTakeRequest,
) -> GenerationBatch:
    try:
        return service.select_generation_batch_take(project_id, batch_id, request)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation batch not found") from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/generation/confirm",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
)
async def confirm_autonomous_generation(
    project_id: str,
    request: ConfirmGenerationRequest,
) -> GenerationJob:
    """Route, freeze, authorize and submit one generation from one confirmation."""
    if not request.authorize or not request.rights_attested:
        raise HTTPException(status_code=422, detail="请先完成权利确认")
    try:
        job, _decision = service.create_autonomous_generation_job(project_id, request)
        expected_cost = job.quote.max_cost_usd if job.quote.billing_mode == "metered_usd" else None
        expected_requests = (
            job.quote.max_generation_requests
            if job.quote.billing_mode != "metered_usd"
            else None
        )
        claimed, claimed_now = service.claim_generation_job(
            job.id,
            ExecuteGenerationJobRequest(
                authorize=True,
                expected_request_sha256=job.request_sha256,
                expected_max_cost_usd=expected_cost,
                expected_max_generation_requests=expected_requests,
                expected_max_paid_outputs=request.expected_max_paid_outputs,
            ),
        )
    except GenerationPreflightError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "GENERATION_PROVIDER_CREDENTIAL_MISSING", "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)

    if claimed_now:
        task = asyncio.create_task(service.execute_generation_job(claimed.id))
        _generation_tasks[claimed.id] = task
        task.add_done_callback(lambda _: _generation_tasks.pop(claimed.id, None))
    return claimed


@app.post(
    "/api/projects/{project_id}/generation-jobs",
    response_model=GenerationJob,
    status_code=status.HTTP_201_CREATED,
)
def create_generation_job(
    project_id: str,
    request: CreateGenerationJobRequest,
) -> GenerationJob:
    try:
        return service.create_generation_job(project_id, request)
    except GenerationPreflightError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.get("/api/generation-jobs/{job_id}", response_model=GenerationJob)
def get_generation_job(job_id: str) -> GenerationJob:
    try:
        return service.get_generation_job(job_id)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc


@app.get(
    "/api/generation-jobs/{job_id}/reconciliation",
    response_model=UnknownSubmissionReconciliation,
)
def get_generation_reconciliation(job_id: str) -> UnknownSubmissionReconciliation:
    try:
        return service.get_generation_reconciliation(job_id)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc


@app.post(
    "/api/generation-jobs/{job_id}/recover-provider-result",
    response_model=GenerationJob,
)
async def recover_generation_provider_result(job_id: str) -> GenerationJob:
    """Continue one known provider task with query/download GETs only."""

    try:
        job = service.get_generation_job(job_id)
        if job.adapter == "mureka_music":
            return await service.recover_mureka_generation_job(job_id)
        if job.adapter == "sunoapi_org":
            return await service.recover_sunoapi_generation_job(job_id)
        raise GenerationJobConflictError(
            "provider-result recovery is not integrated for this generation route"
        )
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (MurekaMusicError, SunoApiError) as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc


@app.post(
    "/api/generation-jobs/{job_id}/verify-lyrics",
    response_model=list[GenerationTake],
)
async def verify_generation_job_lyrics(job_id: str) -> list[GenerationTake]:
    """Read lyric evidence for an existing Suno task; never generate music."""

    try:
        return await service.verify_sunoapi_job_lyrics(job_id)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post(
    "/api/generation-jobs/{job_id}/bind-provider-task-id",
    response_model=GenerationJob,
)
def bind_generation_provider_task_id(
    job_id: str,
    request: BindSunoApiTaskIdRequest,
) -> GenerationJob:
    """Attach a user-found SunoAPI.org task ID; performs no provider request."""

    try:
        return service.bind_sunoapi_recovery_task_id(job_id, request)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post(
    "/api/generation-jobs/{job_id}/reconciliation/import",
    response_model=GenerationTake,
    status_code=status.HTTP_201_CREATED,
)
async def import_generation_reconciliation_audio(
    job_id: str,
    file: UploadFile = File(...),
) -> GenerationTake:
    """Bind one physical file using only lineage derived from the persisted Job."""

    content = await file.read(MAX_AUDIO_BYTES + 1)
    try:
        return service.reconcile_generation_job_with_audio(
            job_id,
            filename=file.filename or "audio.bin",
            content=content,
        )
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except AudioAssetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc


@app.post(
    "/api/generation-jobs/{job_id}/reconciliation/no-result",
    response_model=GenerationReconciliationRecord,
    status_code=status.HTTP_201_CREATED,
)
def confirm_generation_reconciliation_no_result(
    job_id: str,
    request: ConfirmGenerationNoResultRequest,
) -> GenerationReconciliationRecord:
    try:
        return service.reconcile_generation_job_no_result(
            job_id,
            user_confirmed_no_result=request.user_confirmed_no_result,
        )
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc


@app.post(
    "/api/generation-jobs/{job_id}/execute",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
)
async def execute_generation_job(
    job_id: str,
    request: ExecuteGenerationJobRequest,
) -> GenerationJob:
    try:
        job, claimed = service.claim_generation_job(job_id, request)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "GENERATION_PROVIDER_CREDENTIAL_MISSING", "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc

    if claimed:
        task = asyncio.create_task(service.execute_generation_job(job.id))
        _generation_tasks[job.id] = task
        task.add_done_callback(lambda _: _generation_tasks.pop(job.id, None))
    return job


@app.post(
    "/api/generation-jobs/{job_id}/retry-verification",
    response_model=GenerationJob,
)
async def retry_generation_job_verification(
    job_id: str,
    request: RetryGenerationVerificationRequest,
) -> GenerationJob:
    """Retry only a read-only access check; never submit music from this route."""

    try:
        return await service.retry_generation_verification(job_id, request)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except GenerationReconciliationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "reason": str(exc)},
        ) from exc
    except GenerationJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post(
    "/api/generation-jobs/{job_id}/revalidate-quarantined-audio",
    response_model=GenerationJob,
)
def revalidate_quarantined_generation_audio(
    job_id: str,
    request: RevalidateQuarantinedAudioRequest,
) -> GenerationJob:
    """Recheck the exact retained file locally; never contact a Provider."""

    try:
        return service.revalidate_quarantined_generation_audio(job_id, request)
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Generation job not found") from exc
    except (GenerationJobConflictError, DuplicateAudioError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AudioAssetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/api/projects/{project_id}/takes",
    response_model=GenerationTake,
    status_code=status.HTTP_201_CREATED,
)
async def import_take(
    project_id: str,
    run_id: str = Form(...),
    provider: str = Form(..., min_length=1, max_length=120),
    provider_job_id: str | None = Form(default=None, max_length=240),
    file: UploadFile = File(...),
) -> GenerationTake:
    content = await file.read(MAX_AUDIO_BYTES + 1)
    try:
        return service.import_take(
            project_id,
            run_id,
            filename=file.filename or "audio.bin",
            content=content,
            provider=provider,
            provider_job_id=provider_job_id,
        )
    except AudioAssetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DuplicateAudioError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    except InvalidRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post("/api/takes/{take_id}/evaluation", response_model=GenerationTake)
def evaluate_take(take_id: str, request: EvaluateTakeRequest) -> GenerationTake:
    try:
        return service.evaluate_take(take_id, request)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc


@app.post(
    "/api/projects/{project_id}/take-comparisons",
    response_model=TakeComparisonEvidence,
    status_code=status.HTTP_201_CREATED,
)
def record_take_comparison(
    project_id: str,
    request: CreateTakeComparisonRequest,
) -> TakeComparisonEvidence:
    try:
        return service.record_take_comparison(project_id, request)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Compared Take not found") from exc
    except (TakeComparisonContractError, AudioEvidenceContractError) as exc:
        detail = (
            {"code": exc.code, "reason": str(exc)}
            if isinstance(exc, TakeComparisonContractError)
            else {
                "code": "TAKE_COMPARISON_AUDIO_NOT_READY",
                "reason": str(exc),
            }
        )
        raise HTTPException(status_code=409, detail=detail) from exc
    except GenerationJobNotFoundError as exc:
        raise HTTPException(status_code=409, detail="Generation task lineage is unavailable") from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=409, detail="Creative run lineage is unavailable") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/audio-evidence",
    response_model=AudioEvidenceMarker,
    status_code=status.HTTP_201_CREATED,
)
def add_audio_evidence(
    project_id: str,
    request: CreateAudioEvidenceRequest,
) -> AudioEvidenceMarker:
    try:
        return service.add_audio_evidence(project_id, request)
    except AudioEvidenceContractError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.post(
    "/api/projects/{project_id}/takes/{take_id}/physical-analysis",
    response_model=GenerationTake,
)
def analyze_take_physical(
    project_id: str,
    take_id: str,
) -> GenerationTake:
    try:
        return service.analyze_take_physical(project_id, take_id)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except (AudioAssetUnavailableError, AudioEvidenceContractError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ReferenceAudioError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.get(
    "/api/projects/{project_id}/provider-benchmark",
    response_model=ProviderBenchmarkSnapshot,
)
def provider_benchmark(
    project_id: str,
    run_id: str | None = Query(default=None),
) -> ProviderBenchmarkSnapshot:
    try:
        return service.provider_benchmark(project_id, run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.patch(
    "/api/projects/{project_id}/audio-evidence/{marker_id}",
    response_model=AudioEvidenceMarker,
)
def update_audio_evidence(
    project_id: str,
    marker_id: str,
    request: UpdateAudioEvidenceRequest,
) -> AudioEvidenceMarker:
    try:
        return service.update_audio_evidence(project_id, marker_id, request)
    except AudioEvidenceNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Audio evidence marker not found") from exc
    except AudioEvidenceContractError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.put(
    "/api/projects/{project_id}/takes/{take_id}/acceptance",
    response_model=TakeAcceptanceAssessment,
)
def assess_take(
    project_id: str,
    take_id: str,
    request: AssessTakeRequest,
) -> TakeAcceptanceAssessment:
    try:
        return service.assess_take(project_id, take_id, request)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except RunNotFoundError as exc:
        raise HTTPException(status_code=409, detail="Take run lineage is unavailable") from exc
    except TakeAcceptanceContractError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)


@app.get("/api/takes/{take_id}/audio")
@app.head("/api/takes/{take_id}/audio", include_in_schema=False)
def play_take_audio(
    take_id: str,
    request: Request,
    download: bool = Query(default=False),
) -> Response:
    """Stream one registered take; this endpoint never accepts a filesystem path."""

    try:
        take, handle, size_bytes = service.open_take_audio(take_id)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except AudioAssetUnavailableError as exc:
        raise HTTPException(status_code=404, detail="Audio asset unavailable") from exc

    media_type = _safe_audio_media_type(take.mime_type)
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": _audio_content_disposition(take.filename, download=download),
        "Cache-Control": "private, no-store",
    }
    if request.method == "HEAD":
        handle.close()
        headers["Content-Length"] = str(size_bytes)
        return Response(
            status_code=status.HTTP_200_OK,
            media_type=media_type,
            headers=headers,
        )

    range_header = request.headers.get("range")
    if not range_header:
        headers["Content-Length"] = str(size_bytes)
        return StreamingResponse(
            _stream_audio(handle, start=0, content_length=size_bytes),
            status_code=status.HTTP_200_OK,
            media_type=media_type,
            headers=headers,
        )

    try:
        start, end = _parse_audio_range(range_header, size_bytes)
    except RangeNotSatisfiableError:
        handle.close()
        headers.update(
            {
                "Content-Range": f"bytes */{size_bytes}",
                "Content-Length": "0",
            }
        )
        return Response(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            media_type=media_type,
            headers=headers,
        )

    content_length = end - start + 1
    headers.update(
        {
            "Content-Range": f"bytes {start}-{end}/{size_bytes}",
            "Content-Length": str(content_length),
        }
    )
    return StreamingResponse(
        _stream_audio(handle, start=start, content_length=content_length),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type=media_type,
        headers=headers,
    )


@app.post("/api/projects/{project_id}/takes/{take_id}/release-package")
def download_release_package(
    project_id: str,
    take_id: str,
    request: ReleasePackageRequest,
) -> Response:
    """Create a local release-evidence ZIP; it never contacts a Provider."""

    try:
        artifact = service.build_release_package(project_id, take_id, request)
    except TakeNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Take not found") from exc
    except (InvalidProjectIdError, ProjectNotFoundError) as exc:
        _raise_project_lookup(exc)
    except (GenerationJobConflictError, ReleasePackageError, AudioEvidenceContractError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AudioAssetUnavailableError as exc:
        raise HTTPException(status_code=409, detail="Registered audio asset is unavailable") from exc

    return Response(
        content=artifact.content,
        media_type="application/zip",
        headers={
            "Content-Disposition": _audio_content_disposition(
                artifact.filename,
                download=True,
            ),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _raise_project_lookup(exc: Exception) -> None:
    if isinstance(exc, InvalidProjectIdError):
        raise HTTPException(status_code=400, detail="Invalid project id") from exc
    raise HTTPException(status_code=404, detail="Project not found") from exc
