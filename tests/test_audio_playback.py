import asyncio
import json
import wave
import zipfile
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.models import CreateProjectRequest, StartRunRequest
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService


def _wav_bytes(duration_seconds: float = 1.024) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        required_bytes = round(8000 * 2 * duration_seconds)
        payload = (bytes(range(256)) * ((required_bytes // 256) + 1))[:required_bytes]
        audio.writeframes(payload)
    return buffer.getvalue()


def _service_with_take(tmp_path: Path) -> tuple[MusicDirectorService, str, bytes]:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    project = service.create_project(
        CreateProjectRequest(
            title="Registered audio playback",
            inspiration="验证已经登记的本地音频可以安全地在浏览器中分段播放",
            creation_mode="instrumental_music",
            intent="音频播放验收",
            target_duration_seconds=30,
            vocals="instrumental",
        )
    )
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, queued.id))
    content = _wav_bytes()
    take = service.import_take(
        project.id,
        completed.id,
        filename="试听 版本 A.wav",
        content=content,
        provider="manual-test",
    )
    return service, take.id, content


def test_registered_take_audio_supports_full_inline_and_download(tmp_path: Path) -> None:
    original_service = main.service
    playback_service, take_id, content = _service_with_take(tmp_path)
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            inline = client.get(f"/api/takes/{take_id}/audio")
            download = client.get(f"/api/takes/{take_id}/audio?download=true")
            metadata = client.head(f"/api/takes/{take_id}/audio")
    finally:
        main.service = original_service

    assert inline.status_code == 200
    assert inline.content == content
    assert inline.headers["accept-ranges"] == "bytes"
    assert inline.headers["content-length"] == str(len(content))
    assert inline.headers["content-type"].startswith("audio/")
    assert inline.headers["content-disposition"].startswith("inline;")
    assert "filename*=UTF-8''" in inline.headers["content-disposition"]

    assert download.status_code == 200
    assert download.content == content
    assert download.headers["content-disposition"].startswith("attachment;")

    assert metadata.status_code == 200
    assert metadata.content == b""
    assert metadata.headers["content-length"] == str(len(content))
    assert metadata.headers["accept-ranges"] == "bytes"
    assert metadata.headers["content-disposition"].startswith("inline;")


def test_release_package_preserves_registered_original_and_lineage(tmp_path: Path) -> None:
    original_service = main.service
    release_service, take_id, content = _service_with_take(tmp_path)
    project = release_service.repository.list()[0]
    take = project.takes[0]
    main.service = release_service
    try:
        with TestClient(main.app) as client:
            response = client.post(
                f"/api/projects/{project.id}/takes/{take_id}/release-package",
                json={
                    "expected_take_sha256": take.sha256,
                    "release_title": "试听成品",
                    "rights_holder": "测试权利人",
                    "composer": "测试作曲者",
                    "lyricist": None,
                    "performer": "纯音乐",
                    "intended_platforms": ["netease_cloud_music", "qq_music"],
                    "commercial_rights_attested": True,
                    "source_rights_attested": True,
                },
            )
    finally:
        main.service = original_service

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/zip")
    assert response.headers["content-disposition"].startswith("attachment;")
    with zipfile.ZipFile(BytesIO(response.content)) as package:
        assert package.read(f"原始音频/{take.filename}") == content
        manifest = json.loads(package.read("发行证据/manifest.json"))
    assert manifest["audio_original"]["sha256"] == take.sha256
    assert manifest["audio_original"]["original_bytes_preserved"] is True
    assert manifest["creative_lineage"]["run_id"] == take.run_id
    assert manifest["boundary"].startswith("This is a creator-supplied evidence package")


def test_release_package_rejects_stale_take_binding_without_writing(tmp_path: Path) -> None:
    original_service = main.service
    release_service, take_id, _ = _service_with_take(tmp_path)
    project = release_service.repository.list()[0]
    main.service = release_service
    try:
        with TestClient(main.app) as client:
            response = client.post(
                f"/api/projects/{project.id}/takes/{take_id}/release-package",
                json={
                    "expected_take_sha256": "0" * 64,
                    "release_title": "试听成品",
                    "rights_holder": "测试权利人",
                    "composer": "测试作曲者",
                    "intended_platforms": ["douyin_soda"],
                    "commercial_rights_attested": True,
                    "source_rights_attested": True,
                },
            )
    finally:
        main.service = original_service

    assert response.status_code == 409
    assert release_service.repository.get(project.id).revision == project.revision


def test_registered_take_audio_supports_browser_byte_ranges(tmp_path: Path) -> None:
    original_service = main.service
    playback_service, take_id, content = _service_with_take(tmp_path)
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            bounded = client.get(
                f"/api/takes/{take_id}/audio",
                headers={"Range": "bytes=10-29"},
            )
            open_ended = client.get(
                f"/api/takes/{take_id}/audio",
                headers={"Range": f"bytes={len(content) - 12}-"},
            )
            suffix = client.get(
                f"/api/takes/{take_id}/audio",
                headers={"Range": "bytes=-16"},
            )
    finally:
        main.service = original_service

    assert bounded.status_code == 206
    assert bounded.content == content[10:30]
    assert bounded.headers["content-range"] == f"bytes 10-29/{len(content)}"
    assert bounded.headers["content-length"] == "20"
    assert bounded.headers["accept-ranges"] == "bytes"

    assert open_ended.status_code == 206
    assert open_ended.content == content[-12:]
    assert open_ended.headers["content-range"] == (
        f"bytes {len(content) - 12}-{len(content) - 1}/{len(content)}"
    )

    assert suffix.status_code == 206
    assert suffix.content == content[-16:]
    assert suffix.headers["content-range"] == (
        f"bytes {len(content) - 16}-{len(content) - 1}/{len(content)}"
    )


def test_invalid_or_unsatisfied_range_returns_416(tmp_path: Path) -> None:
    original_service = main.service
    playback_service, take_id, content = _service_with_take(tmp_path)
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            out_of_bounds = client.get(
                f"/api/takes/{take_id}/audio",
                headers={"Range": f"bytes={len(content)}-"},
            )
            malformed = client.get(
                f"/api/takes/{take_id}/audio",
                headers={"Range": "bytes=not-a-range"},
            )
            multiple = client.get(
                f"/api/takes/{take_id}/audio",
                headers={"Range": "bytes=0-1,4-5"},
            )
    finally:
        main.service = original_service

    for response in (out_of_bounds, malformed, multiple):
        assert response.status_code == 416
        assert response.content == b""
        assert response.headers["content-range"] == f"bytes */{len(content)}"
        assert response.headers["content-length"] == "0"
        assert response.headers["accept-ranges"] == "bytes"


def test_audio_route_rejects_unknown_take_and_registered_path_escape(tmp_path: Path) -> None:
    original_service = main.service
    playback_service, take_id, _ = _service_with_take(tmp_path)
    project = playback_service.repository.list()[0]
    take = project.takes[0]
    outside = tmp_path / "outside.wav"
    outside.write_bytes(_wav_bytes())
    project.takes[0] = take.model_copy(
        update={
            "relative_path": "../outside.wav",
            "size_bytes": outside.stat().st_size,
        }
    )
    playback_service.repository.save(project)
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            escaped = client.get(f"/api/takes/{take_id}/audio")
            unknown = client.get("/api/takes/not-registered/audio")
    finally:
        main.service = original_service

    assert escaped.status_code == 404
    assert escaped.json()["detail"] == "Audio asset unavailable"
    assert unknown.status_code == 404
    assert unknown.json()["detail"] == "Take not found"


def test_media_health_detects_missing_registered_take_and_degrades_service(
    tmp_path: Path,
) -> None:
    original_service = main.service
    playback_service, take_id, _ = _service_with_take(tmp_path)
    project = playback_service.repository.list()[0]
    take = project.takes[0]
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            ready = client.get(f"/api/projects/{project.id}/media-health")
            assert ready.status_code == 200
            assert ready.json()["status"] == "READY"
            assert ready.json()["entries"][0]["checksum_verified"] is True

            (playback_service.audio_store.root / take.relative_path).unlink()
            degraded = client.get(f"/api/projects/{project.id}/media-health")
            service_health = client.get("/api/health")
    finally:
        main.service = original_service

    assert degraded.status_code == 200
    assert degraded.json()["status"] == "DEGRADED"
    assert degraded.json()["degraded_count"] == 1
    assert degraded.json()["entries"] == [
        {
            "project_id": project.id,
            "asset_id": take_id,
            "asset_type": "take",
            "filename": take.filename,
            "status": "MISSING",
            "reason": "registered physical file is missing",
            "expected_size_bytes": take.size_bytes,
            "observed_size_bytes": None,
            "checksum_verified": False,
        }
    ]
    assert service_health.json()["status"] == "DEGRADED"
    assert service_health.json()["components"]["registered_media"] == "DEGRADED"


def test_manual_audio_evidence_is_time_bounded_editable_and_requires_physical_take(
    tmp_path: Path,
) -> None:
    original_service = main.service
    playback_service, take_id, _ = _service_with_take(tmp_path)
    project = playback_service.repository.list()[0]
    take = project.takes[0]
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            created = client.post(
                f"/api/projects/{project.id}/audio-evidence",
                json={
                    "take_id": take_id,
                    "start_ms": 100,
                    "end_ms": 500,
                    "category": "strength",
                    "observation": "开头的短促颗粒让脉冲出现，但没有遮蔽主层。",
                    "confidence": 1,
                    "intentional_artifact": True,
                    "user_verdict": "preserve",
                },
            )
            assert created.status_code == 201, created.text
            marker = created.json()
            assert marker["source"] == "manual"

            changed = client.patch(
                f"/api/projects/{project.id}/audio-evidence/{marker['id']}",
                json={
                    "start_ms": 200,
                    "end_ms": 600,
                    "category": "transition",
                    "observation": "调整后标记脉冲进入稳定区间的边界。",
                    "confidence": 0.9,
                    "intentional_artifact": True,
                    "user_verdict": "confirmed",
                },
            )
            assert changed.status_code == 200
            assert changed.json()["start_ms"] == 200
            assert changed.json()["category"] == "transition"

            outside = client.post(
                f"/api/projects/{project.id}/audio-evidence",
                json={
                    "take_id": take_id,
                    "start_ms": 0,
                    "end_ms": 999_999,
                    "category": "issue",
                    "observation": "这个范围越过物理时长。",
                },
            )
            assert outside.status_code == 422
            assert "measured take duration" in outside.json()["detail"]

            (playback_service.audio_store.root / take.relative_path).unlink()
            missing = client.post(
                f"/api/projects/{project.id}/audio-evidence",
                json={
                    "take_id": take_id,
                    "start_ms": 0,
                    "end_ms": 100,
                    "category": "observation",
                    "observation": "物理文件缺失时不能保存听感证据。",
                },
            )
    finally:
        main.service = original_service

    assert missing.status_code == 422
    assert "physical Take is not verified" in missing.json()["detail"]
    persisted = playback_service.repository.get(project.id)
    assert len(persisted.audio_evidence) == 1
    assert persisted.audio_evidence[0].user_verdict == "confirmed"


def test_four_layer_acceptance_cannot_override_duration_hard_failure(
    tmp_path: Path,
) -> None:
    original_service = main.service
    playback_service, take_id, _ = _service_with_take(tmp_path)
    project = playback_service.repository.list()[0]
    main.service = playback_service
    try:
        with TestClient(main.app) as client:
            marker = client.post(
                f"/api/projects/{project.id}/audio-evidence",
                json={
                    "take_id": take_id,
                    "start_ms": 0,
                    "end_ms": 800,
                    "category": "observation",
                    "observation": "实际试听确认短片段结构与音色状态。",
                    "user_verdict": "confirmed",
                },
            ).json()
            review_ids = [
                "intent-service",
                "emotional-trajectory",
                "structural-function",
                "instrumental-boundary",
            ]
            assessed = client.put(
                f"/api/projects/{project.id}/takes/{take_id}/acceptance",
                json={
                    "rights_and_delivery_confirmed": True,
                    "reviews": [
                        {
                            "criterion_id": criterion_id,
                            "status": "PASS",
                            "rationale": "人工试听后确认此项符合当前项目要求。",
                            "evidence_marker_ids": [marker["id"]],
                        }
                        for criterion_id in review_ids
                    ],
                    "user_verdict": "ACCEPT",
                    "user_reason": "我愿意接受这个版本作为试听结果。",
                },
            )
    finally:
        main.service = original_service

    assert assessed.status_code == 200, assessed.text
    payload = assessed.json()
    assert payload["overall_status"] == "BLOCKED"
    duration = next(item for item in payload["criteria"] if item["criterion_id"] == "duration-target")
    assert duration["status"] == "FAIL"
    assert duration["hard_failure"] is True
    assert payload["user_verdict"] == "ACCEPT"


def test_four_layer_acceptance_requires_time_evidence_and_can_accept_matching_take(
    tmp_path: Path,
) -> None:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    project = service.create_project(
        CreateProjectRequest(
            title="Five second acceptance",
            inspiration="用五秒钟的稳定脉冲验证四层作品验收",
            creation_mode="instrumental_music",
            intent="短音频验收",
            target_duration_seconds=5,
            vocals="instrumental",
        )
    )
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, queued.id))
    take = service.import_take(
        project.id,
        completed.id,
        filename="five-seconds.wav",
        content=_wav_bytes(5),
        provider="manual-test",
    )
    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            physical = client.post(
                f"/api/projects/{project.id}/takes/{take.id}/physical-analysis"
            )
            assert physical.status_code == 200, physical.text
            assert physical.json()["deterministic_audio_analysis"]["analyzer_version"] == "1.0.0"
            assert physical.json()["audio_qc"]["level"] == "TECHNICAL_ATTENTION"
            assert physical.json()["audio_qc"]["metrics"]["integrated_lufs"] is not None
            assert physical.json()["audio_qc"]["metrics"]["true_peak_dbtp"] is not None
            with_physical = client.get(f"/api/projects/{project.id}").json()
            persisted_take = next(item for item in with_physical["takes"] if item["id"] == take.id)
            assert persisted_take["audio_qc"]["sha256"] == take.sha256
            deterministic = [
                item
                for item in with_physical["audio_evidence"]
                if item["take_id"] == take.id and item["source"] == "deterministic_analysis"
            ]
            assert deterministic
            assert "本地 PCM 物理分析" in deterministic[0]["observation"]

            no_evidence = client.put(
                f"/api/projects/{project.id}/takes/{take.id}/acceptance",
                json={
                    "rights_and_delivery_confirmed": True,
                    "reviews": [{
                        "criterion_id": "emotional-trajectory",
                        "status": "PASS",
                        "rationale": "没有时间证据的判断不应被接受。",
                        "evidence_marker_ids": [],
                    }],
                    "user_verdict": "PENDING",
                },
            )
            assert no_evidence.status_code == 422
            assert "time-bounded audio evidence" in no_evidence.json()["detail"]

            marker = client.post(
                f"/api/projects/{project.id}/audio-evidence",
                json={
                    "take_id": take.id,
                    "start_ms": 0,
                    "end_ms": 4900,
                    "category": "strength",
                    "observation": "完整五秒内脉冲连续，结构没有中断。",
                    "user_verdict": "confirmed",
                },
            ).json()
            assessed = client.put(
                f"/api/projects/{project.id}/takes/{take.id}/acceptance",
                json={
                    "rights_and_delivery_confirmed": True,
                    "reviews": [
                        {
                            "criterion_id": criterion_id,
                            "status": "PASS",
                            "rationale": "人工试听并引用了完整时间范围。",
                            "evidence_marker_ids": [marker["id"]],
                        }
                        for criterion_id in (
                            "intent-service",
                            "emotional-trajectory",
                            "structural-function",
                            "instrumental-boundary",
                        )
                    ],
                    "user_verdict": "ACCEPT",
                    "user_reason": "实体文件、结构和声音意图都符合这次五秒验收要求。",
                },
            )
    finally:
        main.service = original_service

    assert assessed.status_code == 200, assessed.text
    assert assessed.json()["overall_status"] == "ACCEPTED"
    persisted = service.repository.get(project.id)
    assert persisted.take_acceptance[0].overall_status == "ACCEPTED"
    assert any(item.evidence_type == "take_acceptance" for item in persisted.taste_evidence)


def test_minimax_is_not_exposed_as_audio_review_without_endpoint_benchmark() -> None:
    with TestClient(main.app) as client:
        response = client.get("/api/audio-review/capabilities")
    assert response.status_code == 200
    capability = response.json()[0]
    assert capability["adapter_id"] == "minimax-general-audio-review"
    assert capability["status"] == "UNAVAILABLE"
    assert capability["benchmark_status"] == "NOT_RUN"
    assert capability["supported_tasks"] == []
    assert "不能写入 model_analysis" in capability["boundary"]
