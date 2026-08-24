from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone

import httpx
import pytest

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import GenerationPreflightError
from app.backend.music_director.generation_projection import compile_generation_projection
from app.backend.music_director.models import CreateProjectRequest, CreativeProject
from app.backend.music_director.sunoapi_adapter import (
    SUNOAPI_POLLING_CALLBACK_URL,
    SunoApiAdapter,
    SunoApiAmbiguousSubmissionError,
    SunoApiPayloadError,
    SunoApiProviderTerminalError,
    SunoApiRecoveryRequiredError,
)
from app.backend.music_director.sunoapi_generation import (
    SUNOAPI_NEGATIVE_TAGS_LIMIT,
    SUNOAPI_STYLE_LIMIT,
    _pack_complete_semantic_units,
    compile_sunoapi_generation_preflight_from_intent,
)


API_KEY = "sunoapi-test-key-not-a-real-secret"
NOW = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)


def _payload() -> dict[str, object]:
    return {
        "customMode": True,
        "instrumental": False,
        "model": "V5",
        "callBackUrl": SUNOAPI_POLLING_CALLBACK_URL,
        "prompt": "[Verse]\n雨停了\n灯还亮着",
        "style": "Mandopop; 82 BPM; intimate vocal; restrained verse; open chorus",
        "title": "雨后信号",
        "negativeTags": "shouting, flat dynamics",
    }


def _success_record(status: str = "SUCCESS") -> dict[str, object]:
    return {
        "taskId": "task-123",
        "status": status,
        "response": {
            "taskId": "task-123",
            "sunoData": [
                {
                    "id": "song-a",
                    "audioUrl": "https://cdn.sunoapi.org/song-a.mp3",
                    "duration": 181.25,
                    "prompt": _payload()["prompt"],
                    "tags": "Mandopop, intimate vocal",
                },
                {
                    "id": "song-b",
                    "audioUrl": "https://cdn.sunoapi.org/song-b.mp3",
                    "duration": 183.5,
                    "prompt": _payload()["prompt"],
                    "tags": "Mandopop, intimate vocal",
                },
            ],
        },
    }


def test_read_only_credit_verification_reports_balance_without_generation() -> None:
    observed: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        assert request.headers["authorization"] == f"Bearer {API_KEY}"
        return httpx.Response(200, json={"code": 200, "msg": "success", "data": 137.0})

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
    )
    verification = asyncio.run(adapter.verify_credits())

    assert verification.available_credits == 137
    assert verification.status == "credit_endpoint_accessible"
    assert [request.method for request in observed] == ["GET"]
    assert observed[0].url.path == "/api/v1/generate/credit"


def test_one_submission_polls_and_preserves_both_paid_outputs() -> None:
    calls: Counter[tuple[str, str]] = Counter()
    record_reads = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal record_reads
        calls[(request.method, request.url.path)] += 1
        if request.url.path == "/api/v1/generate":
            assert request.method == "POST"
            assert request.headers["authorization"] == f"Bearer {API_KEY}"
            return httpx.Response(
                200,
                json={"code": 200, "msg": "success", "data": {"taskId": "task-123"}},
            )
        if request.url.path == "/api/v1/generate/record-info":
            record_reads += 1
            assert request.url.params["taskId"] == "task-123"
            data = (
                {"taskId": "task-123", "status": "FIRST_SUCCESS"}
                if record_reads == 1
                else _success_record()
            )
            return httpx.Response(200, json={"code": 200, "msg": "success", "data": data})
        assert request.url.host == "cdn.sunoapi.org"
        assert "authorization" not in request.headers
        song = request.url.path.rsplit("/", 1)[-1].split(".", 1)[0]
        return httpx.Response(200, content=b"ID3" + song.encode(), headers={"content-type": "audio/mpeg"})

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=0,
        host_resolver=lambda _host: ("8.8.8.8",),
    )
    result = asyncio.run(adapter.compose(_payload()))

    assert calls[("POST", "/api/v1/generate")] == 1
    assert calls[("GET", "/api/v1/generate/record-info")] == 2
    assert result.task_id == "task-123"
    assert [track.song_id for track in result.tracks] == ["song-a", "song-b"]
    assert [track.provider_duration_ms for track in result.tracks] == [181_250, 183_500]
    assert [track.provider_prompt for track in result.tracks] == [
        _payload()["prompt"],
        _payload()["prompt"],
    ]
    assert all(track.audio_bytes.startswith(b"ID3") for track in result.tracks)
    assert result.callback_delivery_used is False


def test_timestamped_lyrics_reads_existing_output_without_generation() -> None:
    observed: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        assert request.headers["authorization"] == f"Bearer {API_KEY}"
        assert request.url.path == "/api/v1/generate/get-timestamped-lyrics"
        assert request.method == "POST"
        assert request.read() == b'{"taskId":"task-123","audioId":"song-a"}'
        return httpx.Response(
            200,
            json={
                "code": 200,
                "msg": "success",
                "data": {
                    "alignedWords": [
                        {"word": "雨停了", "startS": 1.2, "endS": 2.0, "success": True},
                        {"word": "灯还亮着", "startS": 2.1, "endS": 3.4, "success": True},
                    ],
                    "hootCer": 0.25,
                },
            },
        )

    evidence = asyncio.run(
        SunoApiAdapter(
            credential_reader=lambda: API_KEY,
            transport=httpx.MockTransport(handler),
        ).get_timestamped_lyrics("task-123", "song-a")
    )

    assert len(observed) == 1
    assert evidence.task_id == "task-123"
    assert evidence.audio_id == "song-a"
    assert [segment.text for segment in evidence.segments] == ["雨停了", "灯还亮着"]
    assert evidence.provider_alignment_value == 0.25
    assert len(evidence.response_sha256) == 64


def test_recorded_track_prompt_falls_back_to_task_param_echo() -> None:
    expected_prompt = str(_payload()["prompt"])

    async def handler(request: httpx.Request) -> httpx.Response:
        record = _success_record()
        record["param"] = {"prompt": expected_prompt}
        for track in record["response"]["sunoData"]:
            track.pop("prompt")
        return httpx.Response(200, json={"code": 200, "data": record})

    tracks = asyncio.run(
        SunoApiAdapter(
            credential_reader=lambda: API_KEY,
            transport=httpx.MockTransport(handler),
            poll_interval_seconds=0,
        ).get_recorded_tracks("task-123")
    )

    assert [track.provider_prompt for track in tracks] == [
        expected_prompt,
        expected_prompt,
    ]


def test_callback_exception_does_not_override_complete_polled_pair() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generate":
            return httpx.Response(200, json={"code": 200, "data": {"taskId": "task-123"}})
        if request.url.path == "/api/v1/generate/record-info":
            return httpx.Response(
                200,
                json={"code": 200, "data": _success_record("CALLBACK_EXCEPTION")},
            )
        return httpx.Response(200, content=b"ID3audio", headers={"content-type": "audio/mpeg"})

    result = asyncio.run(
        SunoApiAdapter(
            credential_reader=lambda: API_KEY,
            transport=httpx.MockTransport(handler),
            poll_interval_seconds=0,
            host_resolver=lambda _host: ("8.8.8.8",),
        ).compose(_payload())
    )

    assert result.provider_status == "CALLBACK_EXCEPTION"
    assert len(result.tracks) == 2


def test_incomplete_paid_pair_is_not_silently_promoted() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generate":
            return httpx.Response(200, json={"code": 200, "data": {"taskId": "task-123"}})
        record = _success_record()
        record["response"]["sunoData"] = record["response"]["sunoData"][:1]
        return httpx.Response(200, json={"code": 200, "data": record})

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=0,
    )
    with pytest.raises(SunoApiRecoveryRequiredError) as failure:
        asyncio.run(adapter.compose(_payload()))

    assert failure.value.code == "PAID_OUTPUT_PAIR_INCOMPLETE"
    assert failure.value.trace_id == "task-123"
    assert failure.value.ambiguous_submission is True


def test_callback_exception_without_complete_pair_requires_reconciliation() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generate":
            return httpx.Response(200, json={"code": 200, "data": {"taskId": "task-123"}})
        return httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "taskId": "task-123",
                    "status": "CALLBACK_EXCEPTION",
                    "response": {"sunoData": []},
                },
            },
        )

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=0,
    )
    with pytest.raises(SunoApiAmbiguousSubmissionError) as failure:
        asyncio.run(adapter.compose(_payload()))

    assert failure.value.code == "CALLBACK_EXCEPTION_OUTPUTS_UNRESOLVED"
    assert failure.value.trace_id == "task-123"
    assert failure.value.ambiguous_submission is True


def test_documented_provider_failure_is_definitive_not_local_validation_failure() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/generate":
            return httpx.Response(200, json={"code": 200, "data": {"taskId": "task-123"}})
        return httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "taskId": "task-123",
                    "status": "SENSITIVE_WORD_ERROR",
                    "errorCode": "SENSITIVE_WORD_ERROR",
                    "errorMessage": "provider rejected the submitted content",
                },
            },
        )

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=0,
    )
    with pytest.raises(SunoApiProviderTerminalError) as failure:
        asyncio.run(adapter.compose(_payload()))

    assert failure.value.provider_status == "SENSITIVE_WORD_ERROR"
    assert failure.value.trace_id == "task-123"
    assert failure.value.ambiguous_submission is False


def test_one_failed_asset_keeps_other_track_for_quarantine_and_never_reposts() -> None:
    posts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.url.path == "/api/v1/generate":
            posts += 1
            return httpx.Response(200, json={"code": 200, "data": {"taskId": "task-123"}})
        if request.url.path == "/api/v1/generate/record-info":
            return httpx.Response(200, json={"code": 200, "data": _success_record()})
        if request.url.path.endswith("song-a.mp3"):
            return httpx.Response(200, content=b"ID3first", headers={"content-type": "audio/mpeg"})
        return httpx.Response(404, headers={"content-type": "application/json"})

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
        poll_interval_seconds=0,
        max_asset_download_attempts=2,
        asset_ready_timeout_seconds=1,
        host_resolver=lambda _host: ("8.8.8.8",),
    )
    with pytest.raises(SunoApiRecoveryRequiredError) as failure:
        asyncio.run(adapter.compose(_payload()))

    assert failure.value.trace_id == "task-123"
    assert [track.song_id for track in failure.value.partial_tracks] == ["song-a"]
    assert posts == 1


def test_submission_transport_ambiguity_never_reposts() -> None:
    posts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += request.method == "POST"
        raise httpx.ReadTimeout("lost response", request=request)

    adapter = SunoApiAdapter(
        credential_reader=lambda: API_KEY,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(SunoApiAmbiguousSubmissionError) as failure:
        asyncio.run(adapter.compose(_payload()))

    assert failure.value.ambiguous_submission is True
    assert posts == 1


def test_arbitrary_callback_is_rejected_before_credential_or_network() -> None:
    credential_reads = 0
    network_calls = 0

    def credential() -> str:
        nonlocal credential_reads
        credential_reads += 1
        return API_KEY

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(500)

    payload = _payload()
    payload["callBackUrl"] = "https://webhook.site/not-allowed"
    adapter = SunoApiAdapter(
        credential_reader=credential,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(SunoApiPayloadError) as failure:
        asyncio.run(adapter.compose(payload))

    assert failure.value.code == "UNSAFE_CALLBACK_URL"
    assert credential_reads == 0
    assert network_calls == 0


def test_projection_is_zero_network_agent_selected_and_strict_lyrics() -> None:
    request = CreateProjectRequest(
        title="Window Signal",
        inspiration="写一首雨停后仍能辨认彼此信号的原创中文人声歌",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=90,
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="[Verse]\n男：雨停了\n女：灯还亮着\n\n[Chorus]\n我们还认得彼此",
        vocal_direction="男女轮唱，角色标签不能被唱出来",
    )
    run = HeuristicMusicEngine().direct(
        "project-sunoapi",
        request,
        run_id="run-sunoapi",
        source_revision=1,
    )
    project = CreativeProject(
        id="project-sunoapi",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )

    preview = compile_generation_projection(
        project=project,
        run=run,
        adapter="sunoapi_org",
        duration_ms=90_000,
        now=NOW,
    )

    projection = preview.projection
    assert projection.provider == "sunoapi_org"
    assert projection.model_id == "V5_5"
    assert projection.route == "sunoapi_org.custom_vocal"
    assert projection.payload["customMode"] is True
    assert projection.payload["instrumental"] is False
    assert projection.payload["duration"] == 90
    assert projection.payload["callBackUrl"] == SUNOAPI_POLLING_CALLBACK_URL
    assert "男：" not in projection.payload["prompt"]
    assert "女：" not in projection.payload["prompt"]
    assert "雨停了" in projection.payload["prompt"]
    assert "灯还亮着" in projection.payload["prompt"]
    assert "alternate male and female" in projection.payload["style"]
    role_coverage = next(
        item
        for item in projection.intent_coverage
        if item.intent_path == "vocal.source_role_labels"
    )
    assert role_coverage.status == "APPROXIMATE"
    assert role_coverage.provider_paths == ("style",)
    assert projection.duration_contract == "exact_requested"
    duration_coverage = next(
        item
        for item in projection.intent_coverage
        if item.intent_path == "target_duration_ms"
    )
    assert duration_coverage.status == "DIRECT"
    assert duration_coverage.provider_paths == ("duration",)
    assert projection.billing.max_generation_requests == 1
    assert "two songs" in projection.billing.quota_statement
    assert "task polling" in projection.billing.boundary
    assert "not yet been proven" in projection.billing.boundary
    assert "never submitted again automatically" in projection.billing.boundary
    assert projection.external_requests == 0
    assert projection.repository_writes == 0
    assert projection.credential_reads == 0


def test_new_projection_rejects_an_explicit_older_suno_model_locally() -> None:
    request = CreateProjectRequest(
        title="Latest Model Boundary",
        inspiration="写一首从安静到明亮的原创中文人声歌",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=180,
        vocals="vocal",
        lyrics_language="中文",
    )
    run = HeuristicMusicEngine().direct(
        "project-latest-model",
        request,
        run_id="run-latest-model",
        source_revision=1,
    )
    project = CreativeProject(
        id="project-latest-model",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )

    with pytest.raises(GenerationPreflightError) as failure:
        compile_generation_projection(
            project=project,
            run=run,
            adapter="sunoapi_org",
            model_id="V5",
            duration_ms=180_000,
            now=NOW,
        )

    assert failure.value.code == "SUNOAPI_NEW_GENERATION_REQUIRES_V5_5"


def test_v55_duration_outside_documented_window_is_rejected_before_submission() -> None:
    request = CreateProjectRequest(
        title="Too Long For V55",
        inspiration="写一首完整的原创中文人声歌",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=361,
        vocals="vocal",
        lyrics_language="中文",
    )
    run = HeuristicMusicEngine().direct(
        "project-v55-duration",
        request,
        run_id="run-v55-duration",
        source_revision=1,
    )
    project = CreativeProject(
        id="project-v55-duration",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )

    with pytest.raises(GenerationPreflightError) as failure:
        compile_generation_projection(
            project=project,
            run=run,
            adapter="sunoapi_org",
            duration_ms=361_000,
            now=NOW,
        )

    assert failure.value.code == "SUNOAPI_DURATION_UNSUPPORTED"


def test_long_multisection_intent_is_compressed_with_visible_loss_evidence() -> None:
    request = CreateProjectRequest(
        title="Long Form Signal",
        inspiration="用多段起伏写一首从克制到释放、再回到余韵的原创中文歌曲",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=180,
        vocals="vocal",
        lyrics_language="中文",
    )
    run = HeuristicMusicEngine().direct(
        "project-long-sunoapi",
        request,
        run_id="run-long-sunoapi",
        source_revision=1,
    )
    project = CreativeProject(
        id="project-long-sunoapi",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )
    preview = compile_generation_projection(
        project=project,
        run=run,
        adapter="sunoapi_org",
        duration_ms=180_000,
        now=NOW,
    )
    expanded_sections = tuple(
        section.model_copy(
            update={
                "sound_actions": tuple(
                    f"{section.name}第{index}层加入带有空间移动与力度变化的完整声音动作"
                    for index in range(1, 9)
                )
            }
        )
        for section in preview.intent.sections
    )
    verbose_identity = preview.intent.identity.model_copy(
        update={
            "genre": (
                "Intimate acoustic-led vocal songwriting with restrained textural "
                "expansion — arrangements serve the ache, not a style brand)"
            ),
            "instrumentation": tuple(
                f"{value} with a long explanatory production rationale that remains in the frozen intent"
                for value in preview.intent.identity.instrumentation
            ),
        }
    )
    expanded_intent = preview.intent.model_copy(
        update={"sections": expanded_sections, "identity": verbose_identity}
    )

    compiled = compile_sunoapi_generation_preflight_from_intent(
        intent=expanded_intent,
        title=request.title,
        creation_mode=request.creation_mode,
        now=NOW,
    )

    assert len(str(compiled.payload["style"])) <= SUNOAPI_STYLE_LIMIT
    assert "not a style brand" not in str(compiled.payload["style"])
    assert compiled.projection_loss.passed is True
    identity_items = {
        item.intent_path: item
        for item in compiled.intent_coverage
        if item.intent_path in {"identity.genre", "identity.instrumentation"}
    }
    assert identity_items["identity.genre"].status == "APPROXIMATE"
    assert identity_items["identity.instrumentation"].status == "APPROXIMATE"
    assert identity_items["identity.genre"].budget_outcome == "compressed"
    assert identity_items["identity.instrumentation"].budget_outcome == "compressed"
    action_items = [
        item
        for item in compiled.intent_coverage
        if item.intent_path.endswith(".sound_actions")
    ]
    assert len(action_items) == len(expanded_sections)
    assert any(
        item.status == "APPROXIMATE" and item.budget_outcome == "compressed"
        for item in action_items
    )
    assert set(compiled.projection_loss.compressed_paths).issuperset(
        item.intent_path for item in action_items if item.status == "APPROXIMATE"
    )


def test_sunoapi_negative_tags_are_bounded_and_auditable() -> None:
    """A provider field overflow must never reach a paid Suno submission."""

    request = CreateProjectRequest(
        title="Avoidance Boundary",
        inspiration="写一首有清楚叙事和克制动态的原创中文歌曲",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=180,
        vocals="vocal",
        lyrics_language="中文",
    )
    run = HeuristicMusicEngine().direct(
        "project-negative-tags",
        request,
        run_id="run-negative-tags",
        source_revision=1,
    )
    project = CreativeProject(
        id="project-negative-tags",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )
    preview = compile_generation_projection(
        project=project,
        run=run,
        adapter="sunoapi_org",
        duration_ms=180_000,
        now=NOW,
    )
    expanded = preview.intent.model_copy(
        update={
            "prohibited": (
                "不要模仿任何具名艺术家或复制任何既有歌曲",
                "不要克隆真实人物声音",
                "不要把人声标签写进歌词正文",
                *(f"不要使用第 {index} 个重复而冗长的制作套路" for index in range(1, 80)),
            )
        }
    )

    compiled = compile_sunoapi_generation_preflight_from_intent(
        intent=expanded,
        title=request.title,
        creation_mode=request.creation_mode,
        now=NOW,
    )

    negative_tags = str(compiled.payload["negativeTags"])
    assert len(negative_tags) <= SUNOAPI_NEGATIVE_TAGS_LIMIT
    assert "no imitation or copying of named artists, works, or real voices" in negative_tags
    assert "do not sing speaker or role labels as lyrics" in negative_tags
    prohibition = next(
        item
        for item in compiled.intent_coverage
        if item.intent_path == "intent.prohibited"
    )
    assert prohibition.status == "APPROXIMATE"
    assert prohibition.budget_outcome == "compressed"
    assert "intent.prohibited" in compiled.projection_loss.compressed_paths
    assert "…" not in negative_tags


def test_sunoapi_budget_packs_whole_source_units_without_substrings() -> None:
    first = "At bar 41, first violins enter with a rising countermelody"
    second = "Dynamic ceiling is mf"

    packed = _pack_complete_semantic_units(
        (first, second),
        max_characters=len(second),
    )

    assert packed == second
    assert _pack_complete_semantic_units((first,), max_characters=12) == ""
    assert "At bar" not in packed
