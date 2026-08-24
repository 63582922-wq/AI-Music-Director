"""Offline service-boundary tests for the third-party SunoAPI.org route.

These tests deliberately use a duck-typed in-memory adapter.  They exercise
the paid-task recovery contract without reading a credential or making a
network request.
"""

from __future__ import annotations

import asyncio
import inspect
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.backend.music_director import main
from app.backend.music_director.audio_assets import AudioAssetStore
from app.backend.music_director.models import (
    BindSunoApiTaskIdRequest,
    CreateAudioEvidenceRequest,
    CreateGenerationJobRequest,
    CreateProjectRequest,
    ExecuteGenerationJobRequest,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    GenerationJobConflictError,
    MusicDirectorService,
)
from app.backend.music_director.generation_reconciliation import (
    GenerationReconciliationError,
)
from app.backend.music_director.sunoapi_adapter import (
    SunoApiAmbiguousSubmissionError,
    SunoApiGenerationResult,
    SunoApiProviderTerminalError,
    SunoApiRecordedTrack,
    SunoApiTimestampedLyricSegment,
    SunoApiTimestampedLyrics,
    SunoApiRecoveryRequiredError,
    SunoApiTrackAudio,
)


TASK_ID = "task-offline-service-test"


def _short_mp3(frequency: int) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is unavailable; cannot perform physical MP3 verification")
    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:sample_rate=44100",
            "-t",
            "2",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        check=False,
        capture_output=True,
    )
    if generated.returncode != 0 or not generated.stdout:
        pytest.skip("ffmpeg could not encode a short MP3 in this environment")
    return generated.stdout


def _track(
    song_id: str,
    audio_bytes: bytes,
    *,
    provider_prompt: str | None = None,
) -> SunoApiTrackAudio:
    return SunoApiTrackAudio(
        audio_bytes=audio_bytes,
        song_id=song_id,
        provider_duration_ms=None,
        content_type="audio/mpeg",
        source_url=f"https://cdn.sunoapi.test/{song_id}.mp3",
        provider_prompt=provider_prompt,
    )


def _result(
    first: SunoApiTrackAudio,
    second: SunoApiTrackAudio,
    *,
    provider_status: str = "SUCCESS",
) -> SunoApiGenerationResult:
    return SunoApiGenerationResult(
        task_id=TASK_ID,
        tracks=(first, second),
        provider_status=provider_status,
        received_at=datetime.now(timezone.utc),
    )


class _OfflineSunoApiAdapter:
    def __init__(
        self,
        *,
        first_track: SunoApiTrackAudio,
        second_track: SunoApiTrackAudio,
        fail_after_first_download: bool,
    ) -> None:
        self.first_track = first_track
        self.second_track = second_track
        self.fail_after_first_download = fail_after_first_download
        self.compose_calls = 0
        self.recover_calls: list[str] = []

    def credentials_available(self) -> bool:
        return True

    async def verify_credits(self) -> object:
        return object()

    async def compose(self, payload: object, *, task_observer=None) -> SunoApiGenerationResult:
        self.compose_calls += 1
        assert payload
        if task_observer is not None:
            observed = task_observer(TASK_ID)
            if inspect.isawaitable(observed):
                await observed
        if self.fail_after_first_download:
            raise SunoApiRecoveryRequiredError(
                "one paid output was downloaded; recover the original task",
                code="PAID_OUTPUT_PAIR_DOWNLOAD_INCOMPLETE",
                task_id=TASK_ID,
                partial_tracks=(self.first_track,),
            )
        return _result(self.first_track, self.second_track)

    async def recover_task(self, task_id: str) -> SunoApiGenerationResult:
        self.recover_calls.append(task_id)
        assert task_id == TASK_ID
        return _result(self.first_track, self.second_track)


class _OfflineSunoLyricsAdapter(_OfflineSunoApiAdapter):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.timestamped: dict[str, tuple[str, ...]] = {}
        self.lyrics_calls: list[tuple[str, str]] = []

    async def get_recorded_tracks(
        self,
        task_id: str,
    ) -> tuple[SunoApiRecordedTrack, ...]:
        assert task_id == TASK_ID
        return (
            SunoApiRecordedTrack(
                song_id=self.first_track.song_id,
                provider_prompt=self.first_track.provider_prompt,
                provider_tags=None,
            ),
            SunoApiRecordedTrack(
                song_id=self.second_track.song_id,
                provider_prompt=self.second_track.provider_prompt,
                provider_tags=None,
            ),
        )

    async def get_timestamped_lyrics(
        self,
        task_id: str,
        audio_id: str,
    ) -> SunoApiTimestampedLyrics:
        self.lyrics_calls.append((task_id, audio_id))
        assert task_id == TASK_ID
        lines = self.timestamped[audio_id]
        return SunoApiTimestampedLyrics(
            task_id=task_id,
            audio_id=audio_id,
            segments=tuple(
                SunoApiTimestampedLyricSegment(
                    text=line,
                    start_seconds=float(index),
                    end_seconds=float(index) + 0.8,
                    alignment_succeeded=True,
                )
                for index, line in enumerate(lines)
            ),
            provider_alignment_value=0.5,
            response_sha256=("a" if audio_id == "song-a" else "b") * 64,
            received_at=datetime.now(timezone.utc),
        )


def _selected_service(
    tmp_path: Path,
    adapter: _OfflineSunoApiAdapter,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        sunoapi_adapter=adapter,  # type: ignore[arg-type]
    )
    project = service.create_project(
        CreateProjectRequest(
            title="Offline SunoAPI.org service contract",
            inspiration="用克制钢琴和温暖弦乐写一首原创器乐作品",
            creation_mode="instrumental_music",
            intent="原创器乐作品",
            vocals="instrumental",
            target_duration_seconds=30,
        )
    )
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return service, project.id, run.id


def _selected_vocal_service(
    tmp_path: Path,
    adapter: _OfflineSunoApiAdapter,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        sunoapi_adapter=adapter,  # type: ignore[arg-type]
    )
    project = service.create_project(
        CreateProjectRequest(
            title="Offline Suno lyric evidence",
            inspiration="用具体生活细节写一首失去以后重新站起来的中文歌",
            creation_mode="vocal_song",
            intent="原创中文人声作品",
            vocals="vocal",
            lyrics_language="中文",
            lyrics_seed="灯还亮着\n房间空了一半\n我学着重新站立",
            vocal_preference="female_lead",
            target_duration_seconds=180,
        )
    )
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return service, project.id, run.id


def _claimed_job(service: MusicDirectorService, project_id: str, run_id: str):
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            adapter="sunoapi_org",
            duration_seconds=30,
            terms_attested=True,
        ),
    )
    assert job.quote.max_paid_outputs == 2
    claimed, did_claim = service.claim_generation_job(
        job.id,
        ExecuteGenerationJobRequest(
            authorize=True,
            expected_request_sha256=job.request_sha256,
            expected_max_generation_requests=1,
            expected_max_paid_outputs=2,
        ),
    )
    assert did_claim is True
    return claimed


def _unknown_without_task_id(
    service: MusicDirectorService,
    adapter: _OfflineSunoApiAdapter,
    project_id: str,
    run_id: str,
):
    async def ambiguous_without_task_id(payload: object, *, task_observer=None):
        adapter.compose_calls += 1
        assert payload
        assert task_observer is not None
        raise SunoApiAmbiguousSubmissionError(
            "transport certainty was lost before a task ID was returned"
        )

    adapter.compose = ambiguous_without_task_id  # type: ignore[method-assign]
    job = _claimed_job(service, project_id, run_id)
    unresolved = asyncio.run(service.execute_generation_job(job.id))
    assert unresolved.status == "UNKNOWN_SUBMISSION"
    assert unresolved.provider_song_id is None
    return unresolved


def _take_files(service: MusicDirectorService, project_id: str, take_ids: list[str]) -> dict[str, bytes]:
    project = service.get_project(project_id)
    takes = {take.id: take for take in project.takes if take.id in take_ids}
    assert set(takes) == set(take_ids)
    return {
        take.provider_job_id or "": (service.audio_store.root / take.relative_path).read_bytes()
        for take in takes.values()
    }


def test_partial_paid_output_is_bound_and_task_id_survives_unknown_submission(
    tmp_path: Path,
) -> None:
    first_bytes = _short_mp3(440)
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", first_bytes),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=True,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)

    finished = asyncio.run(service.execute_generation_job(job.id))

    assert finished.status == "UNKNOWN_SUBMISSION"
    assert finished.provider_song_id == TASK_ID
    assert finished.provider_callback_delivery_status == "CALLBACK_DELIVERY_NOT_USED"
    assert finished.error is not None
    assert finished.error.code == "PAID_OUTPUT_PAIR_DOWNLOAD_INCOMPLETE"
    assert finished.error.ambiguous_submission is True
    assert len(finished.take_ids) == 1
    assert finished.provider_output_ids == ["song-a"]
    assert _take_files(service, project_id, finished.take_ids) == {"song-a": first_bytes}
    partial_take = next(
        take
        for take in service.get_project(project_id).takes
        if take.id == finished.take_ids[0]
    )
    assert partial_take.deterministic_audio_analysis is None
    assert partial_take.quality_assessment is None
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []


def test_recovery_uses_get_only_and_completes_the_existing_two_take_job(
    tmp_path: Path,
) -> None:
    first_bytes = _short_mp3(440)
    second_bytes = _short_mp3(660)
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", first_bytes),
        second_track=_track("song-b", second_bytes),
        fail_after_first_download=True,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)
    unresolved = asyncio.run(service.execute_generation_job(job.id))
    assert unresolved.status == "UNKNOWN_SUBMISSION"

    recovered = asyncio.run(service.recover_sunoapi_generation_job(job.id))

    assert recovered.status == "VERIFIED"
    assert recovered.provider_song_id == TASK_ID
    assert recovered.provider_output_ids == ["song-a", "song-b"]
    assert len(recovered.take_ids) == 2
    assert recovered.take_id == recovered.take_ids[0]
    assert _take_files(service, project_id, recovered.take_ids) == {
        "song-a": first_bytes,
        "song-b": second_bytes,
    }
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == [TASK_ID]


def test_successful_compose_preserves_both_physical_paid_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_bytes = _short_mp3(440)
    second_bytes = _short_mp3(660)
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", first_bytes),
        second_track=_track("song-b", second_bytes),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)

    finished = asyncio.run(service.execute_generation_job(job.id))

    assert finished.status == "VERIFIED"
    assert finished.provider_song_id == TASK_ID
    assert finished.provider_output_ids == ["song-a", "song-b"]
    assert len(finished.take_ids) == 2
    assert _take_files(service, project_id, finished.take_ids) == {
        "song-a": first_bytes,
        "song-b": second_bytes,
    }
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []
    project = service.get_project(project_id)
    takes = [
        take
        for take_id in finished.take_ids
        for take in project.takes
        if take.id == take_id
    ]
    assert len(takes) == 2
    assert all(take.deterministic_audio_analysis is not None for take in takes)
    assert all(take.quality_assessment is not None for take in takes)

    def unexpected_reanalysis(*_args, **_kwargs):
        raise AssertionError("completed analysis must be skipped")

    monkeypatch.setattr(service, "analyze_take_physical", unexpected_reanalysis)
    monkeypatch.setattr(service, "assess_take_quality", unexpected_reanalysis)
    refreshed = service._best_effort_analyze_verified_takes(finished)
    assert refreshed.status == "VERIFIED"
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []

    second_marker = service.add_audio_evidence(
        project_id,
        CreateAudioEvidenceRequest(
            take_id=finished.take_ids[1],
            start_ms=100,
            end_ms=500,
            category="arrangement",
            observation="第二个付费版本的开头进入更快，可独立作为比较证据",
            confidence=0.9,
        ),
    )
    assert second_marker.take_id == finished.take_ids[1]


def test_vocal_outputs_store_separate_matched_and_deviated_lyrics_evidence(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoLyricsAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_vocal_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)
    prompt = job.request_payload["prompt"]
    assert isinstance(prompt, str)
    sung_lines = tuple(
        line.strip()
        for line in prompt.splitlines()
        if line.strip() and not line.strip().startswith("[")
    )
    assert len(sung_lines) >= 3
    adapter.first_track = _track(
        "song-a",
        adapter.first_track.audio_bytes,
        provider_prompt=prompt,
    )
    adapter.second_track = _track(
        "song-b",
        adapter.second_track.audio_bytes,
        provider_prompt=prompt,
    )
    adapter.timestamped = {
        "song-a": sung_lines,
        "song-b": (sung_lines[-1], sung_lines[0], sung_lines[0]),
    }

    finished = asyncio.run(service.execute_generation_job(job.id))
    assert finished.status == "VERIFIED"
    project = service.get_project(project_id)
    takes = {
        take.provider_job_id: take
        for take in project.takes
        if take.generation_job_id == job.id
    }

    assert takes["song-a"].lyrics_fidelity is not None
    assert takes["song-a"].lyrics_fidelity.status == "MATCHED"
    assert takes["song-a"].lyrics_fidelity.ordered_coverage_ratio == 1
    assert takes["song-b"].lyrics_fidelity is not None
    assert takes["song-b"].lyrics_fidelity.status == "DEVIATED"
    assert takes["song-b"].lyrics_fidelity.missing_occurrence_count > 0
    assert takes["song-b"].lyrics_fidelity.reordered_occurrence_count > 0
    assert adapter.compose_calls == 1
    assert adapter.lyrics_calls == [(TASK_ID, "song-a"), (TASK_ID, "song-b")]

    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            response = client.post(
                f"/api/generation-jobs/{job.id}/verify-lyrics"
            )
        assert response.status_code == 200
        assert [item["lyrics_fidelity"]["status"] for item in response.json()] == [
            "MATCHED",
            "DEVIATED",
        ]
    finally:
        main.service = original_service
    assert adapter.compose_calls == 1


def test_paid_output_analysis_failure_is_isolated_from_its_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_bytes = _short_mp3(440)
    second_bytes = _short_mp3(660)
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", first_bytes),
        second_track=_track("song-b", second_bytes),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)
    original_analyze = service.analyze_take_physical
    attempted_take_ids: list[str] = []

    def fail_first_analysis(project_id_arg: str, take_id: str):
        attempted_take_ids.append(take_id)
        if len(attempted_take_ids) == 1:
            raise RuntimeError("offline analyzer unavailable for first Take")
        return original_analyze(project_id_arg, take_id)

    monkeypatch.setattr(service, "analyze_take_physical", fail_first_analysis)

    finished = asyncio.run(service.execute_generation_job(job.id))
    persisted_job = service.get_generation_job(job.id)
    project = service.get_project(project_id)
    takes = {
        take.id: take
        for take in project.takes
        if take.id in finished.take_ids
    }

    assert finished.status == "VERIFIED"
    assert persisted_job.status == "VERIFIED"
    assert finished.error is None
    assert attempted_take_ids == finished.take_ids
    assert takes[finished.take_ids[0]].deterministic_audio_analysis is None
    assert takes[finished.take_ids[0]].quality_assessment is None
    assert takes[finished.take_ids[1]].deterministic_audio_analysis is not None
    assert takes[finished.take_ids[1]].quality_assessment is not None
    assert _take_files(service, project_id, finished.take_ids) == {
        "song-a": first_bytes,
        "song-b": second_bytes,
    }
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []


def test_callback_exception_with_two_physical_outputs_is_recovered_as_verified(
    tmp_path: Path,
) -> None:
    first = _track("song-a", _short_mp3(440))
    second = _track("song-b", _short_mp3(660))
    adapter = _OfflineSunoApiAdapter(
        first_track=first,
        second_track=second,
        fail_after_first_download=False,
    )

    async def callback_degraded_compose(payload: object, *, task_observer=None):
        adapter.compose_calls += 1
        assert payload
        if task_observer is not None:
            observed = task_observer(TASK_ID)
            if inspect.isawaitable(observed):
                await observed
        return _result(first, second, provider_status="CALLBACK_EXCEPTION")

    adapter.compose = callback_degraded_compose  # type: ignore[method-assign]
    service, _project_id, run_id = _selected_service(tmp_path, adapter)
    project_id = service.list_projects()[0].id
    job = _claimed_job(service, project_id, run_id)

    finished = asyncio.run(service.execute_generation_job(job.id))

    assert finished.status == "VERIFIED"
    assert finished.provider_completion_status == "CALLBACK_EXCEPTION"
    assert (
        finished.provider_callback_delivery_status
        == "CALLBACK_DELIVERY_DEGRADED"
    )
    assert len(finished.take_ids) == 2
    assert adapter.compose_calls == 1


def test_documented_provider_terminal_failure_is_recorded_as_rejected(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )

    async def provider_rejected(payload: object, *, task_observer=None):
        adapter.compose_calls += 1
        assert payload
        if task_observer is not None:
            observed = task_observer(TASK_ID)
            if inspect.isawaitable(observed):
                await observed
        raise SunoApiProviderTerminalError(
            "provider rejected the submitted content",
            provider_status="SENSITIVE_WORD_ERROR",
            code="SENSITIVE_WORD_ERROR",
            task_id=TASK_ID,
        )

    adapter.compose = provider_rejected  # type: ignore[method-assign]
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)

    finished = asyncio.run(service.execute_generation_job(job.id))

    assert finished.status == "REJECTED"
    assert finished.provider_song_id == TASK_ID
    assert finished.provider_completion_status == "SENSITIVE_WORD_ERROR"
    assert finished.error is not None
    assert finished.error.code == "SENSITIVE_WORD_ERROR"
    assert finished.error.ambiguous_submission is False


def test_local_disk_failure_keeps_paid_task_unknown_and_recoverable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)

    def unavailable_disk(*_args, **_kwargs):
        raise OSError("offline-test disk unavailable")

    monkeypatch.setattr(
        service.audio_store,
        "store_generated_provider_mp3",
        unavailable_disk,
    )
    monkeypatch.setattr(service.audio_store, "quarantine", unavailable_disk)

    finished = asyncio.run(service.execute_generation_job(job.id))

    assert finished.status == "UNKNOWN_SUBMISSION"
    assert finished.provider_song_id == TASK_ID
    assert finished.error is not None
    assert finished.error.ambiguous_submission is True
    assert finished.provider_output_ids == ["song-a", "song-b"]
    assert finished.take_ids == []
    assert adapter.compose_calls == 1


def test_suno_unknown_without_task_id_cannot_be_corrupted_by_single_file_reconciliation(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )

    async def ambiguous_without_task_id(payload: object, *, task_observer=None):
        adapter.compose_calls += 1
        assert payload
        assert task_observer is not None
        raise SunoApiAmbiguousSubmissionError(
            "transport certainty was lost before a task ID was returned"
        )

    adapter.compose = ambiguous_without_task_id  # type: ignore[method-assign]
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)
    unresolved = asyncio.run(service.execute_generation_job(job.id))

    assert unresolved.status == "UNKNOWN_SUBMISSION"
    assert unresolved.provider_song_id is None
    contract = service.get_generation_reconciliation(job.id)
    assert contract.provider_lookup_capability == "USER_TASK_ID_REQUIRED"
    assert "BIND_PROVIDER_TASK_ID" in contract.allowed_actions
    assert "IMPORT_EXISTING_AUDIO" not in contract.allowed_actions
    assert "RECOVER_PROVIDER_RESULT" not in contract.allowed_actions

    with pytest.raises(GenerationReconciliationError) as failure:
        service.reconcile_generation_job_with_audio(
            job.id,
            filename="one-of-two.mp3",
            content=_short_mp3(880),
        )
    assert failure.value.code == "SUNOAPI_PAIR_REQUIRED_FOR_RECONCILIATION"

    # The aggregate remains loadable and the unresolved paid boundary remains
    # intact; the rejected manual action writes neither a Take nor a fake pair.
    restored = service.get_project(project_id)
    restored_job = next(item for item in restored.generation_jobs if item.id == job.id)
    assert restored_job.status == "UNKNOWN_SUBMISSION"
    assert restored_job.take_ids == []
    assert restored_job.provider_output_ids == []
    assert restored.takes == []


def test_suno_unknown_with_task_id_only_offers_get_only_pair_recovery(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=True,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    job = _claimed_job(service, project_id, run_id)
    unresolved = asyncio.run(service.execute_generation_job(job.id))
    assert unresolved.provider_song_id == TASK_ID

    contract = service.get_generation_reconciliation(job.id)
    assert contract.provider_lookup_capability == "GET_ONLY_KNOWN_TASK"
    assert "RECOVER_PROVIDER_RESULT" in contract.allowed_actions
    assert "BIND_PROVIDER_TASK_ID" not in contract.allowed_actions
    assert "IMPORT_EXISTING_AUDIO" not in contract.allowed_actions


def test_user_found_task_id_is_bound_then_recovers_two_outputs_across_reload(
    tmp_path: Path,
) -> None:
    first_bytes = _short_mp3(440)
    second_bytes = _short_mp3(660)
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", first_bytes),
        second_track=_track("song-b", second_bytes),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    unresolved = _unknown_without_task_id(
        service, adapter, project_id, run_id
    )

    bound = service.bind_sunoapi_recovery_task_id(
        unresolved.id,
        BindSunoApiTaskIdRequest(task_id=TASK_ID),
    )
    assert bound.status == "UNKNOWN_SUBMISSION"
    assert bound.provider_song_id == TASK_ID
    assert bound.error == unresolved.error
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []

    # Persisted identity is the recovery anchor even after process/repository reload.
    reloaded = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        sunoapi_adapter=adapter,  # type: ignore[arg-type]
    )
    reloaded_job = reloaded.get_generation_job(unresolved.id)
    assert reloaded_job.status == "UNKNOWN_SUBMISSION"
    assert reloaded_job.provider_song_id == TASK_ID

    recovered = asyncio.run(
        reloaded.recover_sunoapi_generation_job(unresolved.id)
    )
    assert recovered.status == "VERIFIED"
    assert recovered.provider_song_id == TASK_ID
    assert recovered.provider_output_ids == ["song-a", "song-b"]
    assert len(recovered.take_ids) == 2
    assert len(set(recovered.take_ids)) == 2
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == [TASK_ID]
    assert _take_files(reloaded, project_id, recovered.take_ids) == {
        "song-a": first_bytes,
        "song-b": second_bytes,
    }

    restored_again = JsonProjectRepository(tmp_path / "projects").get(project_id)
    final_job = next(
        item for item in restored_again.generation_jobs if item.id == unresolved.id
    )
    assert final_job.status == "VERIFIED"
    assert final_job.provider_output_ids == ["song-a", "song-b"]
    assert final_job.take_ids == recovered.take_ids


def test_task_id_binding_rejects_invalid_or_repeated_identity(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    unresolved = _unknown_without_task_id(
        service, adapter, project_id, run_id
    )

    for invalid in ("short", "task id with spaces", "https://example.test/task"):
        with pytest.raises(ValidationError):
            BindSunoApiTaskIdRequest(task_id=invalid)

    request = BindSunoApiTaskIdRequest(task_id=TASK_ID)
    service.bind_sunoapi_recovery_task_id(unresolved.id, request)
    with pytest.raises(GenerationJobConflictError, match="already bound"):
        service.bind_sunoapi_recovery_task_id(unresolved.id, request)

    persisted = service.get_generation_job(unresolved.id)
    assert persisted.status == "UNKNOWN_SUBMISSION"
    assert persisted.provider_song_id == TASK_ID
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []


def test_task_id_binding_api_validates_and_persists_without_provider_io(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    unresolved = _unknown_without_task_id(
        service, adapter, project_id, run_id
    )
    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            invalid = client.post(
                f"/api/generation-jobs/{unresolved.id}/bind-provider-task-id",
                json={"task_id": "not a task id"},
            )
            assert invalid.status_code == 422
            assert service.get_generation_job(unresolved.id).provider_song_id is None

            bound = client.post(
                f"/api/generation-jobs/{unresolved.id}/bind-provider-task-id",
                json={"task_id": TASK_ID},
            )
            assert bound.status_code == 200
            assert bound.json()["status"] == "UNKNOWN_SUBMISSION"
            assert bound.json()["provider_song_id"] == TASK_ID

            duplicate = client.post(
                f"/api/generation-jobs/{unresolved.id}/bind-provider-task-id",
                json={"task_id": TASK_ID},
            )
            assert duplicate.status_code == 409
    finally:
        main.service = original_service

    assert adapter.compose_calls == 1
    assert adapter.recover_calls == []


def test_failed_get_only_recovery_keeps_binding_and_can_be_retried(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )
    original_recover = adapter.recover_task
    recovery_attempts = 0

    async def fail_once(task_id: str) -> SunoApiGenerationResult:
        nonlocal recovery_attempts
        recovery_attempts += 1
        if recovery_attempts == 1:
            adapter.recover_calls.append(task_id)
            raise SunoApiAmbiguousSubmissionError(
                "temporary record lookup failure",
                code="RECORD_LOOKUP_TEMPORARILY_UNAVAILABLE",
                trace_id=task_id,
            )
        return await original_recover(task_id)

    adapter.recover_task = fail_once  # type: ignore[method-assign]
    service, project_id, run_id = _selected_service(tmp_path, adapter)
    unresolved = _unknown_without_task_id(
        service, adapter, project_id, run_id
    )
    service.bind_sunoapi_recovery_task_id(
        unresolved.id,
        BindSunoApiTaskIdRequest(task_id=TASK_ID),
    )

    first_attempt = asyncio.run(
        service.recover_sunoapi_generation_job(unresolved.id)
    )
    assert first_attempt.status == "UNKNOWN_SUBMISSION"
    assert first_attempt.provider_song_id == TASK_ID
    assert first_attempt.error is not None
    assert first_attempt.error.code == "RECORD_LOOKUP_TEMPORARILY_UNAVAILABLE"

    second_attempt = asyncio.run(
        service.recover_sunoapi_generation_job(unresolved.id)
    )
    assert second_attempt.status == "VERIFIED"
    assert second_attempt.provider_song_id == TASK_ID
    assert len(second_attempt.take_ids) == 2
    assert adapter.compose_calls == 1
    assert adapter.recover_calls == [TASK_ID, TASK_ID]


def test_task_id_binding_blocks_non_unknown_and_non_suno_jobs(
    tmp_path: Path,
) -> None:
    adapter = _OfflineSunoApiAdapter(
        first_track=_track("song-a", _short_mp3(440)),
        second_track=_track("song-b", _short_mp3(660)),
        fail_after_first_download=False,
    )
    service, project_id, run_id = _selected_service(tmp_path / "suno", adapter)
    suno_submitting = _claimed_job(service, project_id, run_id)
    with pytest.raises(GenerationJobConflictError, match="UNKNOWN_SUBMISSION"):
        service.bind_sunoapi_recovery_task_id(
            suno_submitting.id,
            BindSunoApiTaskIdRequest(task_id=TASK_ID),
        )

    other_service, other_project_id, other_run_id = _selected_service(
        tmp_path / "eleven",
        _OfflineSunoApiAdapter(
            first_track=_track("other-a", _short_mp3(330)),
            second_track=_track("other-b", _short_mp3(550)),
            fail_after_first_download=False,
        ),
    )
    other_service.eleven_music_adapter.credentials_available = lambda: True  # type: ignore[method-assign]
    other_job = other_service.create_generation_job(
        other_project_id,
        CreateGenerationJobRequest(
            run_id=other_run_id,
            adapter="eleven_music",
            duration_seconds=30,
            terms_attested=True,
        ),
    )
    other_claimed, did_claim = other_service.claim_generation_job(
        other_job.id,
        ExecuteGenerationJobRequest(
            authorize=True,
            expected_request_sha256=other_job.request_sha256,
            expected_max_cost_usd=other_job.quote.max_cost_usd,
        ),
    )
    assert did_claim is True
    other_unknown = other_service._finish_generation_job(
        other_claimed,
        status="UNKNOWN_SUBMISSION",
        code="AMBIGUOUS_NETWORK_SUBMISSION",
        message="provider result could not be determined",
        ambiguous=True,
    )
    with pytest.raises(GenerationJobConflictError, match="SunoAPI.org"):
        other_service.bind_sunoapi_recovery_task_id(
            other_unknown.id,
            BindSunoApiTaskIdRequest(task_id=TASK_ID),
        )
