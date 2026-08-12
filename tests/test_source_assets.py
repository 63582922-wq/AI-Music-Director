from __future__ import annotations

import hashlib
import io
import math
import struct
import time
import wave
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter

from app.backend.music_director import main
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService
from app.backend.music_director.source_assets import (
    MAX_AGENT_SOURCE_TOTAL_CHARS,
    MAX_AGENT_SOURCE_TEXT_CHARS,
    MAX_EXTRACTED_TEXT_CHARS,
    SourceAssetStore,
    creative_source_context,
)


def _empty_project(client: TestClient, title: str = "Source-first work") -> dict:
    response = client.post(
        "/api/projects",
        json={
            "title": title,
            "inspiration": "",
            "creation_mode": "undecided",
            "intent": "从素材探索音乐",
            "target_duration_seconds": 90,
            "vocals": "undecided",
        },
    )
    assert response.status_code == 201
    return response.json()


def _wait_for_run(client: TestClient, run_id: str) -> dict:
    for _ in range(100):
        payload = client.get(f"/api/runs/{run_id}").json()
        if payload["status"] not in {"QUEUED", "RUNNING"}:
            return payload
        time.sleep(0.01)
    raise AssertionError("run did not finish")


def _png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (32, 18), color=(38, 62, 88)).save(output, format="PNG")
    return output.getvalue()


def _docx_bytes(text: str) -> bytes:
    output = io.BytesIO()
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", document)
    return output.getvalue()


def _blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _wav_bytes(*, frequency_hz: float = 440, duration_seconds: float = 2.0) -> bytes:
    sample_rate = 16_000
    frame_count = round(sample_rate * duration_seconds)
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        frames = bytearray()
        for index in range(frame_count):
            value = round(0.35 * 32767 * math.sin(2 * math.pi * frequency_hz * index / sample_rate))
            frames.extend(struct.pack("<h", value))
        audio.writeframes(bytes(frames))
    return output.getvalue()


def test_text_source_is_persisted_snapshotted_and_used_by_baseline(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            project = _empty_project(client)
            content = "未来城市的噪声里，一次微弱而温暖的信号决定不再服从原来的节拍。".encode()
            uploaded = client.post(
                f"/api/projects/{project['id']}/sources",
                data={
                    "creative_use": "meaning",
                    "fidelity": "preserve_meaning",
                    "user_note": "保留故事的情绪转折，但不要照搬文体。",
                },
                files={"file": ("source.md", content, "text/markdown")},
            )
            assert uploaded.status_code == 201
            asset = uploaded.json()
            assert asset["analysis_status"] == "READY_TEXT"
            assert asset["extracted_text"].startswith("未来城市")
            assert asset["sha256"]

            persisted = client.get(f"/api/projects/{project['id']}").json()
            assert persisted["schema_version"] == 14
            assert persisted["revision"] == 2
            assert persisted["source_assets"][0]["id"] == asset["id"]

            downloaded = client.get(
                f"/api/projects/{project['id']}/sources/{asset['id']}/content"
            )
            assert downloaded.status_code == 200
            assert downloaded.content == content
            assert downloaded.headers["content-type"].startswith("application/octet-stream")
            assert downloaded.headers["content-disposition"].startswith("attachment;")
            assert downloaded.headers["content-security-policy"] == "default-src 'none'; sandbox"
            assert downloaded.headers["x-content-type-options"] == "nosniff"

            started = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            )
            assert started.status_code == 202
            completed = _wait_for_run(client, started.json()["id"])
            assert completed["status"] == "SUCCEEDED"
            assert completed["source_revision"] == 2
            assert completed["source_asset_snapshot"][0]["sha256"] == asset["sha256"]
            assert "未来性" in completed["outputs"]["creative_brief"]["keywords"]
            assert completed["outputs"]["creative_brief"]["creative_freedoms"]
    finally:
        main.service = original_service


def test_image_is_not_misrepresented_as_visual_understanding(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            project = _empty_project(client, "Image-first work")
            uploaded = client.post(
                f"/api/projects/{project['id']}/sources",
                data={"creative_use": "visual_world", "fidelity": "open_interpretation"},
                files={"file": ("night.png", _png_bytes(), "image/png")},
            )
            assert uploaded.status_code == 201
            asset = uploaded.json()
            assert asset["analysis_status"] == "NEEDS_MULTIMODAL_ANALYSIS"
            assert asset["extracted_text"] is None
            assert (asset["image_width"], asset["image_height"]) == (32, 18)
            assert "No visual-semantic model" in asset["analysis_boundary"]

            blocked = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            )
            assert blocked.status_code == 409
            assert "visual analysis" in blocked.json()["detail"]

            updated = client.patch(
                f"/api/projects/{project['id']}/sources/{asset['id']}",
                json={
                    "expected_revision": 2,
                    "creative_use": "visual_world",
                    "fidelity": "open_interpretation",
                    "user_note": "把这张图当成深蓝色夜间空间与微弱暖光的主观联想，不要求逐项还原。",
                    "active": True,
                },
            )
            assert updated.status_code == 200
            still_blocked = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            )
            assert still_blocked.status_code == 409
            assert "visual analysis" in still_blocked.json()["detail"]
    finally:
        main.service = original_service


def test_document_extractors_and_duplicate_gate(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            project = _empty_project(client, "Documents")
            docx = _docx_bytes("一篇关于海边旧广播站和失真记忆的文章")
            first = client.post(
                f"/api/projects/{project['id']}/sources",
                files={"file": ("essay.docx", docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            )
            assert first.status_code == 201
            assert first.json()["analysis_status"] == "READY_TEXT"
            assert "旧广播站" in first.json()["extracted_text"]

            duplicate = client.post(
                f"/api/projects/{project['id']}/sources",
                files={"file": ("copy.docx", docx, "application/octet-stream")},
            )
            assert duplicate.status_code == 409

            pdf = client.post(
                f"/api/projects/{project['id']}/sources",
                files={"file": ("scan.pdf", _blank_pdf_bytes(), "application/pdf")},
            )
            assert pdf.status_code == 201
            assert pdf.json()["analysis_status"] == "NEEDS_MULTIMODAL_ANALYSIS"
            assert pdf.json()["extracted_text"] is None

            unsupported = client.post(
                f"/api/projects/{project['id']}/sources",
                files={"file": ("payload.exe", b"MZ-not-a-source", "application/octet-stream")},
            )
            assert unsupported.status_code == 422
    finally:
        main.service = original_service


def test_excluding_source_creates_revision_without_rewriting_old_run(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            project = _empty_project(client, "Revision lineage")
            asset = client.post(
                f"/api/projects/{project['id']}/sources",
                files={"file": ("note.txt", "保留一次不稳定的呼吸感".encode(), "text/plain")},
            ).json()
            started = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            ).json()
            old_run = _wait_for_run(client, started["id"])

            excluded = client.patch(
                f"/api/projects/{project['id']}/sources/{asset['id']}",
                json={
                    "expected_revision": 2,
                    "creative_use": "spark",
                    "fidelity": "open_interpretation",
                    "user_note": None,
                    "active": False,
                },
            )
            assert excluded.status_code == 200
            latest = client.get(f"/api/projects/{project['id']}").json()
            assert latest["revision"] == 3
            assert latest["source_assets"][0]["active"] is False
            historical = next(run for run in latest["runs"] if run["id"] == old_run["id"])
            assert historical["source_revision"] == 2
            assert historical["source_asset_snapshot"][0]["active"] is True
    finally:
        main.service = original_service


def test_reference_audio_is_a_separate_physical_source_and_freezes_agent_evidence(
    tmp_path: Path,
) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            project = _empty_project(client, "Audio-first work")
            content = _wav_bytes()
            uploaded = client.post(
                f"/api/projects/{project['id']}/audio-sources",
                data={
                    "rights_basis": "owned_or_created",
                    "borrow_intent": "借鉴稳定脉冲与逐渐打开的空间感，不复制旋律。",
                    "avoid_intent": "避免照搬音高轮廓，也不要做人声或身份模仿。",
                    "user_note": "这是我自己制作的测试参考。",
                },
                files={"file": ("reference.wav", content, "audio/wav")},
            )
            assert uploaded.status_code == 201, uploaded.text
            asset = uploaded.json()
            assert asset["kind"] == "audio"
            assert asset["analysis_status"] == "READY_AUDIO_PHYSICAL"
            assert asset["audio_rights_basis"] == "owned_or_created"
            assert asset["codec"] == "WAV"
            assert asset["duration_seconds"] == 2.0
            assert asset["sample_rate_hz"] == 16_000
            assert asset["channels"] == 1
            analysis = asset["deterministic_audio_analysis"]
            assert analysis["analyzer_version"] == "1.0.0"
            assert analysis["decoded_sample_rate_hz"] == 8_000
            assert 1 <= len(analysis["waveform_peak_envelope"]) <= 120
            assert analysis["peak_dbfs"] < 0
            assert analysis["rms_dbfs"] < analysis["peak_dbfs"]
            assert analysis["bpm_estimate"] is None
            assert "未估计 BPM" in analysis["evidence_boundary"]

            stored_path = tmp_path / "sources" / asset["relative_path"]
            assert stored_path.is_file()
            assert not (tmp_path / "audio" / asset["relative_path"]).exists()

            downloaded = client.get(
                f"/api/projects/{project['id']}/sources/{asset['id']}/content"
            )
            assert downloaded.status_code == 200
            assert downloaded.content == content
            assert downloaded.headers["content-type"].startswith("audio/wav")
            assert downloaded.headers["content-disposition"].startswith("inline;")

            started = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            )
            assert started.status_code == 202, started.text
            completed = _wait_for_run(client, started.json()["id"])
            assert completed["status"] == "SUCCEEDED"
            assert completed["source_asset_snapshot"][0]["kind"] == "audio"
            order = completed["work_order"]
            assert any(item["id"].startswith("audio-rights-") for item in order["hard_constraints"])
            assert any(item["id"].startswith("audio-avoid-") for item in order["hard_constraints"])
            assert any(item["id"].startswith("audio-borrow-") for item in order["soft_preferences"])
            assert any("PCM" in item["provenance"] for item in order["evidence"])
            assert any("尚无经过能力基准" in item for item in order["unresolved_questions"])
    finally:
        main.service = original_service


def test_reference_audio_rejects_missing_contract_disguised_files_and_fourth_asset(
    tmp_path: Path,
) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            project = _empty_project(client, "Audio gates")
            missing_contract = client.post(
                f"/api/projects/{project['id']}/audio-sources",
                files={"file": ("reference.wav", _wav_bytes(), "audio/wav")},
            )
            assert missing_contract.status_code == 422

            disguised = client.post(
                f"/api/projects/{project['id']}/audio-sources",
                data={
                    "rights_basis": "authorized_reference_only",
                    "borrow_intent": "只借鉴疏密关系",
                },
                files={"file": ("fake.mp3", _wav_bytes(), "audio/mpeg")},
            )
            assert disguised.status_code == 422
            assert "extension does not match" in disguised.json()["detail"]

            for index, frequency in enumerate((220, 330, 440), start=1):
                accepted = client.post(
                    f"/api/projects/{project['id']}/audio-sources",
                    data={
                        "rights_basis": "authorized_reference_only",
                        "borrow_intent": f"参考第 {index} 个文件的空间层次",
                        "avoid_intent": "不复制旋律",
                    },
                    files={
                        "file": (
                            f"reference-{index}.wav",
                            _wav_bytes(frequency_hz=frequency),
                            "audio/wav",
                        )
                    },
                )
                assert accepted.status_code == 201, accepted.text

            fourth = client.post(
                f"/api/projects/{project['id']}/audio-sources",
                data={
                    "rights_basis": "authorized_reference_only",
                    "borrow_intent": "再加一个参考",
                },
                files={"file": ("reference-4.wav", _wav_bytes(frequency_hz=550), "audio/wav")},
            )
            assert fourth.status_code == 422
            assert "maximum of 3" in fourth.json()["detail"]
    finally:
        main.service = original_service


def test_long_text_uses_head_middle_tail_and_preserves_original_file(
    tmp_path: Path,
) -> None:
    store = SourceAssetStore(tmp_path / "sources")
    original_text = (
        "HEAD-ANCHOR\n"
        + ("甲" * 30_000)
        + "\nMIDDLE-ANCHOR\n"
        + ("乙" * 30_000)
        + "\nTAIL-ANCHOR"
    )
    original_bytes = original_text.encode("utf-8")
    asset = store.store(
        project_id="00000000-0000-0000-0000-000000000901",
        revision_added=1,
        filename="long-article.txt",
        content=original_bytes,
        declared_media_type="text/plain",
        creative_use="meaning",
        fidelity="preserve_meaning",
        user_note="头、中、尾都可能包含创作线索",
    )

    assert asset.extraction_truncated is True
    assert asset.extraction_method == "utf8_text_v1+head_middle_tail_v1"
    assert asset.extracted_text_source_chars == len(original_text)
    assert asset.extracted_text_selection is not None
    assert asset.extracted_text_selection.strategy == "head_middle_tail"
    assert [
        segment.position for segment in asset.extracted_text_selection.segments
    ] == ["head", "middle", "tail"]
    assert asset.extracted_text is not None
    assert len(asset.extracted_text) == MAX_EXTRACTED_TEXT_CHARS
    assert "HEAD-ANCHOR" in asset.extracted_text
    assert "MIDDLE-ANCHOR" in asset.extracted_text
    assert "TAIL-ANCHOR" in asset.extracted_text
    assert asset.sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert store.read_verified(asset) == original_bytes
    assert "complete original file" in asset.analysis_boundary

    evidence = creative_source_context([asset])[0]
    excerpt = evidence["extracted_text_excerpt"]
    assert isinstance(excerpt, str)
    assert len(excerpt) == MAX_AGENT_SOURCE_TEXT_CHARS
    assert "HEAD-ANCHOR" in excerpt
    assert "MIDDLE-ANCHOR" in excerpt
    assert "TAIL-ANCHOR" in excerpt
    assert evidence["source_sha256"] == asset.sha256
    assert evidence["source_size_bytes"] == len(original_bytes)
    assert evidence["excerpt_is_truncated"] is True
    coverage = evidence["excerpt_coverage"]
    assert coverage["allocation_strategy"] == "fair_share_waterfill_v1"
    assert coverage["stored_extract_represents_full_text"] is False
    assert coverage["stored_extract_strategy"] == "head_middle_tail"
    assert coverage["normalized_source_text_characters"] == len(original_text)
    assert coverage["stored_extract_selection"]["strategy"] == "head_middle_tail"
    assert coverage["stored_extract_selection"]["segments"] == [
        segment.model_dump(mode="json")
        for segment in asset.extracted_text_selection.segments
    ]
    extracted_coverage = coverage["streams"]["extracted_text"]
    assert extracted_coverage["strategy"] == "head_middle_tail"
    assert [segment["position"] for segment in extracted_coverage["segments"]] == [
        "head",
        "middle",
        "tail",
    ]

    legacy_payload = asset.model_dump(mode="json")
    legacy_payload.pop("extracted_text_source_chars")
    legacy_payload.pop("extracted_text_selection")
    legacy_asset = type(asset).model_validate(legacy_payload)
    assert legacy_asset.extracted_text_source_chars is None
    assert legacy_asset.extracted_text_selection is not None
    assert legacy_asset.extracted_text_selection.strategy == (
        "legacy_unknown_truncated"
    )
    legacy_coverage = creative_source_context([legacy_asset])[0][
        "excerpt_coverage"
    ]
    assert legacy_coverage["normalized_source_text_characters"] is None
    assert legacy_coverage["stored_extract_strategy"] == (
        "legacy_unknown_truncated"
    )
    assert legacy_coverage["stored_extract_selection"]["segments"] == []


def test_multiple_long_sources_share_agent_budget_fairly_without_starvation(
    tmp_path: Path,
) -> None:
    store = SourceAssetStore(tmp_path / "sources")
    assets = []
    original_contents: dict[str, bytes] = {}
    for index in range(4):
        text = (
            f"ASSET-{index}-HEAD|"
            + ("前" * 7_000)
            + f"|ASSET-{index}-MIDDLE|"
            + ("后" * 7_000)
            + f"|ASSET-{index}-TAIL"
        )
        content = text.encode("utf-8")
        asset = store.store(
            project_id="00000000-0000-0000-0000-000000000902",
            revision_added=1,
            filename=f"source-{index}.txt",
            content=content,
            declared_media_type="text/plain",
            creative_use="spark",
            fidelity="open_interpretation",
            user_note=None,
        )
        assets.append(asset)
        original_contents[asset.id] = content

    context = creative_source_context(assets)

    assert len(context) == 4
    allocations = [
        item["excerpt_coverage"]["allocated_agent_text_characters"]
        for item in context
    ]
    assert allocations == [MAX_AGENT_SOURCE_TOTAL_CHARS // 4] * 4
    excerpts = [item["extracted_text_excerpt"] for item in context]
    assert sum(len(excerpt) for excerpt in excerpts if isinstance(excerpt, str)) == (
        MAX_AGENT_SOURCE_TOTAL_CHARS
    )
    for index, (asset, evidence) in enumerate(zip(assets, context, strict=True)):
        excerpt = evidence["extracted_text_excerpt"]
        assert isinstance(excerpt, str)
        assert len(excerpt) <= MAX_AGENT_SOURCE_TEXT_CHARS
        assert f"ASSET-{index}-HEAD" in excerpt
        assert f"ASSET-{index}-MIDDLE" in excerpt
        assert f"ASSET-{index}-TAIL" in excerpt
        assert evidence["excerpt_coverage"]["streams"]["extracted_text"][
            "strategy"
        ] == "head_middle_tail"
        assert store.read_verified(asset) == original_contents[asset.id]
        assert evidence["source_sha256"] == hashlib.sha256(
            original_contents[asset.id]
        ).hexdigest()
