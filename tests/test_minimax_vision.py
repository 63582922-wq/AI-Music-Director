from __future__ import annotations

import asyncio
import io
import json
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.music_director import main
from app.backend.music_director.minimax_vision_adapter import (
    MINIMAX_VISION_ENDPOINT,
    MiniMaxVisionAdapter,
    MiniMaxVisionError,
)
from app.backend.music_director.models import CreativeSourceSemanticAnalysis
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService


def _png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (48, 27), color=(22, 41, 68)).save(output, format="PNG")
    return output.getvalue()


def _wait_for_run(client: TestClient, run_id: str) -> dict:
    for _ in range(100):
        payload = client.get(f"/api/runs/{run_id}").json()
        if payload["status"] not in {"QUEUED", "RUNNING"}:
            return payload
        time.sleep(0.01)
    raise AssertionError("run did not finish")


def test_minimax_vision_adapter_uses_official_vlm_contract_without_retry() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = json.loads(request.content)
        assert request.url.path == MINIMAX_VISION_ENDPOINT
        assert request.headers["authorization"] == "Bearer test-token-plan-key"
        assert payload["image_url"].startswith("data:image/png;base64,")
        assert "音乐创作" in payload["prompt"]
        return httpx.Response(
            200,
            headers={"trace-id": "vision-trace-001"},
            json={"content": "可观察事实：深蓝色矩形。\n创作解释：可使用稀疏低频。\n不确定性：无法判断地点。"},
        )

    adapter = MiniMaxVisionAdapter(
        credential_reader=lambda: "test-token-plan-key",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(
        adapter.analyze(image_bytes=_png_bytes(), media_type="image/png")
    )

    assert len(seen) == 1
    assert result.trace_id == "vision-trace-001"
    assert result.capability_id == "minimax-token-plan-vlm"
    assert "稀疏低频" in result.content


def test_minimax_vision_adapter_redacts_key_from_provider_error() -> None:
    secret = "token-plan-secret-value"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"base_resp": {"status_code": 1004, "status_msg": f"bad {secret}"}},
        )

    adapter = MiniMaxVisionAdapter(
        credential_reader=lambda: secret,
        transport=httpx.MockTransport(handler),
    )
    try:
        asyncio.run(adapter.analyze(image_bytes=_png_bytes(), media_type="image/png"))
    except MiniMaxVisionError as exc:
        assert exc.code == "MINIMAX_1004"
        assert secret not in str(exc)
        assert "[REDACTED]" in str(exc)
    else:
        raise AssertionError("provider rejection should fail")


def test_visual_evidence_rejects_tampered_content_checksum() -> None:
    try:
        CreativeSourceSemanticAnalysis(
            source_sha256="d" * 64,
            prompt="只描述可观察画面。",
            content="可观察事实：蓝色矩形。",
            content_sha256="e" * 64,
            analyzed_at="2026-08-01T00:00:00Z",
            evidence_boundary="Model observation, not ground truth.",
        )
    except ValueError as exc:
        assert "content checksum does not match" in str(exc)
    else:
        raise AssertionError("tampered visual evidence should fail validation")


def test_real_source_api_persists_minimax_evidence_before_deepseek_text_use(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == MINIMAX_VISION_ENDPOINT
        return httpx.Response(
            200,
            headers={"x-trace-id": "source-vision-trace"},
            json={
                "content": (
                    "可观察事实：深蓝色未来城市中有一束微弱暖光。\n"
                    "可能的音乐转译：以低密度纹理和迟到的暖色和声形成转折。\n"
                    "不确定性：图片无法证明真实地点或故事。"
                )
            },
        )

    adapter = MiniMaxVisionAdapter(
        credential_reader=lambda: "test-token-plan-key",
        transport=httpx.MockTransport(handler),
    )
    original_service = main.service
    main.service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        minimax_vision_adapter=adapter,
    )
    try:
        with TestClient(main.app) as client:
            project = client.post(
                "/api/projects",
                json={
                    "title": "MiniMax vision source",
                    "inspiration": "",
                    "creation_mode": "undecided",
                    "intent": "从图片自由探索音乐",
                    "target_duration_seconds": 90,
                    "vocals": "undecided",
                },
            ).json()
            asset = client.post(
                f"/api/projects/{project['id']}/sources",
                data={"creative_use": "visual_world", "fidelity": "open_interpretation"},
                files={"file": ("city.png", _png_bytes(), "image/png")},
            ).json()

            blocked = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            )
            assert blocked.status_code == 409

            analyzed = client.post(
                f"/api/projects/{project['id']}/sources/{asset['id']}/analysis",
                json={"expected_revision": 2},
            )
            assert analyzed.status_code == 200
            evidence = analyzed.json()
            assert evidence["analysis_status"] == "READY_MULTIMODAL"
            assert evidence["semantic_analysis"]["provider"] == "minimax_vision"
            assert evidence["semantic_analysis"]["source_sha256"] == asset["sha256"]
            assert evidence["semantic_analysis"]["content_sha256"]
            assert evidence["semantic_analysis"]["trace_id"] == "source-vision-trace"
            assert calls == 1

            duplicate = client.post(
                f"/api/projects/{project['id']}/sources/{asset['id']}/analysis",
                json={"expected_revision": 3},
            )
            assert duplicate.status_code == 409
            assert calls == 1

            started = client.post(
                f"/api/projects/{project['id']}/runs", json={"engine": "heuristic"}
            )
            assert started.status_code == 202
            completed = _wait_for_run(client, started.json()["id"])
            assert completed["status"] == "SUCCEEDED"
            snapshot = completed["source_asset_snapshot"][0]
            assert snapshot["analysis_status"] == "READY_MULTIMODAL"
            assert "未来城市" in snapshot["semantic_analysis"]["content"]

            latest = client.get(f"/api/projects/{project['id']}").json()
            assert latest["schema_version"] == 14
            assert latest["revision"] == 3
    finally:
        main.service = original_service
