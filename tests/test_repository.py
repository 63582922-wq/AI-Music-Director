import asyncio
import hashlib
import io
import json
import wave
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import canonical_sha256
from app.backend.music_director.models import (
    CreateGenerationJobRequest,
    CreateProjectRequest,
    GenerationTake,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import InvalidProjectIdError, JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService, ProjectTrashConflictError
from app.backend.music_director.take_comparison import (
    CreateTakeComparisonRequest,
    build_take_comparison_evidence,
)

def test_repository_round_trip(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Mural Metro",
            inspiration="佛教壁画、巨大蛋壳空间和地铁在同一个地下文明中相遇",
            intent="空间叙事配乐",
        )
    )

    restored = repository.get(project.id)

    assert restored == project
    assert restored.schema_version == 17
    assert restored.lyric_translations == []
    assert restored.take_comparisons == []
    assert restored.search_rounds == []
    assert restored.audio_evidence == []
    assert (tmp_path / "projects" / f"{project.id}.json").is_file()
    assert repository.list() == [project]


def test_repository_migrates_v14_take_to_empty_audio_qc_slot(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(title="Legacy audio QC", inspiration="旧项目没有音频体检证据")
    )
    take = GenerationTake(
        id="take-v14",
        project_id=project.id,
        run_id="legacy-run",
        filename="legacy.mp3",
        relative_path=f"{project.id}/legacy.mp3",
        sha256="a" * 64,
        mime_type="audio/mpeg",
        size_bytes=128,
        duration_seconds=1,
        provider="Legacy provider",
        imported_at=datetime.now(timezone.utc),
    )
    payload = project.model_dump(mode="json")
    payload["schema_version"] = 14
    legacy_take = take.model_dump(mode="json")
    legacy_take.pop("audio_qc")
    payload["takes"] = [legacy_take]
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.takes[0].audio_qc is None
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 14
    repository.save(migrated)
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == 17
    assert persisted["takes"][0]["audio_qc"] is None


def test_repository_migrates_v15_suno_lyrics_checksum_from_frozen_prompt(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy Suno lyric contract",
            inspiration="写一首关于雨停以后重新出发的中文歌",
            creation_mode="vocal_song",
            intent="原创中文人声作品",
            vocals="vocal",
            lyrics_language="中文",
            lyrics_seed="雨停了\n灯还亮着",
        )
    )
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    service.select_run(project.id, SelectRunRequest(run_id=completed.id))
    job = service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=completed.id,
            adapter="sunoapi_org",
            duration_seconds=180,
            terms_attested=True,
        ),
    )
    prompt = job.request_payload["prompt"]
    assert isinstance(prompt, str)

    payload = repository.get(project.id).model_dump(mode="json")
    payload["schema_version"] = 15
    payload["generation_jobs"][0].pop("lyrics_sha256")
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.generation_jobs[0].lyrics_sha256 == hashlib.sha256(
        prompt.encode("utf-8")
    ).hexdigest()
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 15


def test_repository_migrates_v16_to_empty_lyric_translations_without_writing(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy English lyrics",
            inspiration="An English song saved before reading translations existed",
            creation_mode="vocal_song",
            vocals="vocal",
            lyrics_language="英文",
        )
    )
    payload = project.model_dump(mode="json")
    payload["schema_version"] = 16
    payload.pop("lyric_translations")
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.lyric_translations == []
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 16


def test_clear_trash_removes_only_recoverable_project_records(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    first = service.create_project(
        CreateProjectRequest(title="First", inspiration="第一份可以删除的草稿")
    )
    second = service.create_project(
        CreateProjectRequest(title="Second", inspiration="第二份可以删除的草稿")
    )

    service.trash_project(first.id)
    service.trash_project(second.id)
    cleared = service.clear_trash()

    assert {entry.id for entry in cleared} == {first.id, second.id}
    assert repository.list_trash() == []
    assert repository.list() == []


def _one_second_wav() -> bytes:
    payload = io.BytesIO()
    with wave.open(payload, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8_000)
        handle.writeframes(b"\x00\x00" * 8_000)
    return payload.getvalue()


def test_purge_removes_registered_source_and_take_after_checksum_validation(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(title="Physical purge", inspiration="永久删除必须释放已登记媒体")
    )
    source = service.add_source_asset(
        project.id,
        filename="note.txt",
        content="属于本项目的灵感材料".encode(),
        media_type="text/plain",
        creative_use="spark",
        fidelity="open_interpretation",
        user_note=None,
    )
    take_id = str(uuid4())
    stored = service.audio_store.store(
        project.id,
        take_id,
        "draft.wav",
        _one_second_wav(),
    )
    take = GenerationTake(
        id=take_id,
        project_id=project.id,
        run_id="manual-review",
        provider="Local import",
        imported_at=datetime.now(timezone.utc),
        **stored,
    )

    def attach(latest):
        latest.takes.append(take)
        return take

    repository.mutate(project.id, attach)
    source_path = service.source_store.root / source.relative_path
    take_path = service.audio_store.root / take.relative_path
    service.trash_project(project.id)

    result = service.purge_project(project.id)

    assert result.registered_media_count == 2
    assert not source_path.exists()
    assert not take_path.exists()
    assert repository.list_trash() == []


def test_purge_stops_when_registered_media_no_longer_matches_record(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(title="Do not erase mismatch", inspiration="不确定的文件必须保留")
    )
    source = service.add_source_asset(
        project.id,
        filename="note.txt",
        content=b"original evidence",
        media_type="text/plain",
        creative_use="spark",
        fidelity="open_interpretation",
        user_note=None,
    )
    source_path = service.source_store.root / source.relative_path
    service.trash_project(project.id)
    source_path.write_bytes(b"tampered evidence")

    with pytest.raises(ProjectTrashConflictError, match="登记记录不一致"):
        service.purge_project(project.id)

    assert source_path.exists()
    assert repository.get_trashed(project.id).id == project.id


def test_repository_migrates_v11_to_empty_pairwise_ledger_and_round_trips(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy pairwise ledger",
            inspiration="旧项目没有成对试听证据，迁移时不能凭空创造偏好。",
        )
    )
    payload = project.model_dump(mode="json")
    payload["schema_version"] = 11
    payload.pop("take_comparisons")
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.take_comparisons == []
    assert migrated.generation_batches == []
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 11

    repository.save(migrated)
    restored = repository.get(project.id)
    assert restored == migrated
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 17


def test_repository_revalidates_nested_comparison_before_atomic_replace(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Pairwise integrity",
            inspiration="保存前必须验证成对试听证据，不能让损坏的哈希覆盖唯一项目文件。",
        )
    )
    evidence = build_take_comparison_evidence(
        evidence_id="comparison-1",
        project_id=project.id,
        request=CreateTakeComparisonRequest(
            candidate_take_ids=("take-a", "take-b"),
            selected_take_id="take-b",
            reason="版本 B 的副歌推进更清楚。",
        ),
        candidate_takes=(
            {
                "id": "take-a",
                "project_id": project.id,
                "run_id": "run-1",
                "sha256": "a" * 64,
                "provider": "Mureka",
                "generation_job_id": "job-1",
            },
            {
                "id": "take-b",
                "project_id": project.id,
                "run_id": "run-1",
                "sha256": "b" * 64,
                "provider": "Mureka",
                "generation_job_id": "job-1",
            },
        ),
        created_at=project.created_at,
    )
    valid_project = project.model_copy(update={"take_comparisons": [evidence]})
    repository.save(valid_project)
    path = repository.root / f"{project.id}.json"
    before = path.read_bytes()

    corrupted = evidence.model_copy(update={"reason": "被篡改但没有重算哈希"})
    corrupted_project = valid_project.model_copy(
        update={"take_comparisons": [corrupted]}
    )
    with pytest.raises(ValidationError, match="selection_sha256"):
        repository.save(corrupted_project)

    assert path.read_bytes() == before
    assert repository.get(project.id) == valid_project


def test_repository_migrates_v1_project_without_claiming_model_success(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    request = CreateProjectRequest(
        title="Legacy",
        inspiration="一条旧项目记录需要被安全地迁移为新的版本化运行记录",
        target_duration_seconds=90,
    )
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000009", request)
    outputs = run.outputs
    payload = {
        "schema_version": 1,
        "id": run.project_id,
        "revision": 1,
        "status": "READY_FOR_REVIEW",
        "generation_status": "NOT_CONNECTED",
        "created_at": run.created_at.isoformat(),
        "updated_at": run.completed_at.isoformat(),
        "source": request.model_dump(mode="json"),
        "creative_brief": outputs.creative_brief.model_dump(mode="json"),
        "emotion_profile": outputs.emotion_profile.model_dump(mode="json"),
        "music_dna": outputs.music_dna.model_dump(mode="json"),
        "arrangement": [item.model_dump(mode="json") for item in outputs.arrangement],
        "generation_package": outputs.generation_package.model_dump(mode="json"),
        "critique": outputs.critique.model_dump(mode="json"),
        "trace": [item.model_dump(mode="json") for item in run.trace],
    }
    payload["generation_package"].pop("vocal_status")
    path = repository.root / f"{run.project_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")

    migrated = repository.get(run.project_id)

    assert migrated.schema_version == 17
    assert migrated.runs[0].engine == "heuristic"
    assert migrated.runs[0].engine_version == "heuristic-v1-migrated"
    assert migrated.runs[0].outputs.sound_plan is not None
    assert migrated.runs[0].outputs.generation_package.vocal_status == "undecided"
    assert migrated.runs[0].model is None


def test_repository_rejects_path_traversal(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")

    with pytest.raises(InvalidProjectIdError):
        repository.get("../../secrets")


def test_repository_migrates_v2_scope_without_guessing_everything_is_score(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy score",
            inspiration="一个旧的短片项目需要保留原始用途和历史记录",
            creation_mode="screen_score",
            intent="短片配乐",
            vocals="instrumental",
        )
    )
    payload = project.model_dump(mode="json")
    payload["schema_version"] = 2
    for field in (
        "creation_mode",
        "lyrics_language",
        "lyrics_seed",
        "vocal_direction",
        "reference_notes",
    ):
        payload["source"].pop(field, None)
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.source.creation_mode == "screen_score"
    assert migrated.source.lyrics_language == "跟随创作描述"


def test_repository_migrates_v4_duration_contracts_without_reinterpreting_audio(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy preview",
            inspiration="一个已有三十秒验证片段的器乐项目需要保留真实生成语义",
            creation_mode="instrumental_music",
            vocals="instrumental",
            target_duration_seconds=180,
        )
    )
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    run = asyncio.run(service.execute_run(project.id, queued.id))
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=run.id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )

    payload = repository.get(project.id).model_dump(mode="json")
    payload["schema_version"] = 4
    payload["runs"][0]["outputs"].pop("duration_plan")
    payload["generation_jobs"][0].pop("duration_mode")
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.runs[0].outputs.duration_plan is not None
    assert migrated.runs[0].outputs.duration_plan.recommended_seconds == 180
    assert migrated.generation_jobs[0].duration_mode == "validation_preview"


def test_repository_migrates_v5_without_inventing_search_or_audio_evidence(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy verified direction",
            inspiration="一个已经完成人工选择的旧方向需要无损进入新的搜索与音频证据模型",
            creation_mode="instrumental_music",
            vocals="instrumental",
        )
    )
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    run = asyncio.run(service.execute_run(project.id, queued.id))
    service.select_run(
        project.id,
        SelectRunRequest(run_id=run.id, reason="保留旧选择理由，不推断新的搜索角色"),
    )

    payload = repository.get(project.id).model_dump(mode="json")
    original_runs = payload["runs"]
    original_taste_evidence = payload["taste_evidence"]
    payload["schema_version"] = 5
    payload.pop("search_rounds")
    payload.pop("audio_evidence")
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.search_rounds == []
    assert migrated.audio_evidence == []
    migrated_run = migrated.runs[0].model_dump(mode="json")
    legacy_attempts = migrated_run.pop("stage_attempts")
    expected_run = dict(original_runs[0])
    expected_run.pop("stage_attempts", None)
    assert migrated_run == expected_run
    assert legacy_attempts
    assert all(item["usage_completeness"] == "LEGACY_INCOMPLETE" for item in legacy_attempts)
    assert [item.model_dump(mode="json") for item in migrated.taste_evidence] == (
        original_taste_evidence
    )
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 5


def test_repository_migrates_v7_without_inventing_visual_analysis(tmp_path: Path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy source ledger",
            inspiration="旧版本只保存了图片物理信息，不能在迁移时冒充已经看见。",
        )
    )
    payload = project.model_dump(mode="json")
    payload["schema_version"] = 7
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)

    assert migrated.schema_version == 17
    assert migrated.source_assets == []
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 7


def test_repository_migrates_v8_failed_trace_to_legacy_incomplete_attempt(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy failed Agent",
            inspiration="保留历史失败，但不能补造逐阶段 Token 或 Provider 回执。",
        )
    )
    run = HeuristicMusicEngine().direct(project.id, project.source)
    payload = project.model_dump(mode="json")
    failed_run = run.model_dump(mode="json")
    failed_run["status"] = "FAILED"
    failed_run["current_stage"] = failed_run["trace"][-1]["stage_key"]
    failed_run["trace"][-1]["status"] = "RUNNING"
    failed_run["trace"][-1]["completed_at"] = None
    failed_run["error"] = {
        "code": "AGENT_STAGE_FAILED",
        "stage": failed_run["current_stage"],
        "message": "legacy validation error",
        "retryable": False,
    }
    failed_run.pop("stage_attempts", None)
    payload["runs"] = [failed_run]
    payload["schema_version"] = 8
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)
    restored = migrated.runs[0]

    assert migrated.schema_version == 17
    assert restored.trace[-1].status == "FAILED"
    assert restored.stage_attempts[-1].status == "FAILED"
    assert restored.stage_attempts[-1].usage_completeness == "LEGACY_INCOMPLETE"
    assert restored.stage_attempts[-1].usage.requests == 0
    assert restored.usage == run.usage
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 8


def test_repository_migrates_v9_generation_payload_hash_without_changing_authorization(
    tmp_path: Path,
) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="Legacy generation payload",
            inspiration="旧任务要补充事实 payload hash，但不能改写原授权绑定。",
            creation_mode="instrumental_music",
            vocals="instrumental",
        )
    )
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    run = asyncio.run(service.execute_run(project.id, queued.id))
    service.select_run(project.id, SelectRunRequest(run_id=run.id, reason="本地迁移测试"))
    job = service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=run.id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )

    payload = repository.get(project.id).model_dump(mode="json")
    payload["schema_version"] = 9
    for field in (
        "payload_sha256",
        "projection_route",
        "input_brief_sha256",
        "intent_sha256",
    ):
        payload["generation_jobs"][0].pop(field)
    path = repository.root / f"{project.id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    migrated = repository.get(project.id)
    migrated_job = migrated.generation_jobs[0]

    assert migrated.schema_version == 17
    assert migrated_job.payload_sha256 == canonical_sha256(job.request_payload)
    assert migrated_job.request_sha256 == job.request_sha256
    assert migrated_job.projection_route is None
    assert migrated_job.input_brief_sha256 is None
    assert migrated_job.intent_sha256 is None
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 9
