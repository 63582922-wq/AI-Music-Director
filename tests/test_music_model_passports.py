"""Offline facts for versioned music-model route passports.

These tests read a static registry only.  They must never verify a credential,
submit music, or contact a provider.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.music_model_passports import (
    OBSERVED_AT,
    REGISTRY_VERSION,
    music_model_passport_registry,
)


def _by_route() -> dict[str, object]:
    registry = music_model_passport_registry()
    return {passport.route_id: passport for passport in registry.passports}


def _capabilities(passport) -> dict[str, object]:
    return {item.capability_key: item for item in passport.capabilities}


def _limits(passport) -> dict[str, object]:
    return {item.limit_key: item for item in passport.hard_limits}


def test_registry_is_versioned_sourced_and_returns_isolated_snapshots() -> None:
    first = music_model_passport_registry()
    second = music_model_passport_registry()

    assert first.registry_version == REGISTRY_VERSION == "2026-08-02.1"
    assert first.observed_at == OBSERVED_AT
    assert set(first.evidence_scale) == {
        "G0_UNKNOWN",
        "G1_DOCUMENTED",
        "G2_OFFLINE_CONTRACT",
        "G3_LIVE_PIPELINE",
        "G4_TASK_BENCHMARKED",
        "G5_USER_ACCEPTED",
    }
    assert len(first.passports) == 3
    assert len({passport.route_id for passport in first.passports}) == 3
    assert {passport.model_id for passport in first.passports} == {
        "music-3.0",
        "music_v2",
    }

    for passport in first.passports:
        assert passport.passport_version == REGISTRY_VERSION
        assert passport.observed_at.tzinfo is not None
        assert passport.route_pipeline_evidence_grade == "G3_LIVE_PIPELINE"
        assert passport.route_pipeline_evidence_boundary
        assert passport.source_urls
        assert all(url.startswith("https://") for url in passport.source_urls)
        assert passport.accepted_inputs
        assert passport.hard_limits
        assert passport.fields.direct
        assert passport.fields.compiled
        assert passport.fields.approximate
        assert passport.fields.unsupported
        assert passport.input_guidance.prompt_strategy
        assert passport.input_guidance.high_value_materials
        assert passport.input_guidance.preserve_creative_space
        assert passport.input_guidance.avoid
        assert passport.recommended_for
        assert passport.not_guaranteed
        assert passport.current_evidence
        assert not any(
            evidence.grade in {"G4_TASK_BENCHMARKED", "G5_USER_ACCEPTED"}
            for evidence in passport.current_evidence
        )

    first.passports[0].recommended_for.append("mutated-test-value")
    assert "mutated-test-value" not in second.passports[0].recommended_for


def test_minimax_passport_keeps_duration_multimodal_and_cover_boundaries_truthful() -> None:
    passport = _by_route()["minimax.music-3.0.text-lyrics"]
    capabilities = _capabilities(passport)
    limits = _limits(passport)

    assert passport.provider == "minimax"
    assert passport.model_id == "music-3.0"
    assert passport.product_support_status == "AVAILABLE"
    assert passport.route_pipeline_evidence_grade == "G3_LIVE_PIPELINE"
    assert "only" in passport.route_pipeline_evidence_boundary
    assert limits["prompt_characters"].maximum == 2000
    assert limits["lyrics_characters"].maximum == 3500
    assert "target_duration_seconds" in passport.fields.approximate
    assert "exact_duration_seconds" in passport.fields.unsupported
    assert "direct_image" in passport.fields.unsupported
    assert "reference_audio" in passport.fields.unsupported
    assert any(
        "2000-character" in item
        for item in passport.input_guidance.prompt_strategy
    )

    duration = capabilities["exact_duration_control"]
    assert duration.provider_capability_status == "DOCUMENTED_UNAVAILABLE"
    assert duration.product_support_status == "UNAVAILABLE"
    assert duration.evidence_grade == "G3_LIVE_PIPELINE"
    assert "466.26" in duration.boundary

    cover = capabilities["music_cover"]
    assert cover.provider_capability_status == "DOCUMENTED_AVAILABLE_OTHER_ROUTE"
    assert cover.product_support_status == "GATED"
    assert cover.product_support_status != "AVAILABLE"
    assert capabilities["semantic_audio_review"].evidence_grade == "G0_UNKNOWN"

    live = next(item for item in passport.current_evidence if item.grade == "G3_LIVE_PIPELINE")
    assert "30-second" in live.summary
    assert "466.26" in live.summary
    assert "take:" in live.evidence_ref


def test_eleven_routes_are_separate_and_provider_only_features_are_not_available() -> None:
    routes = _by_route()
    simple = routes["eleven.music_v2.simple-prompt"]
    planned = routes["eleven.music_v2.composition-plan"]

    assert simple.model_id == planned.model_id == "music_v2"
    assert simple.product_support_status == planned.product_support_status == "AVAILABLE"
    assert "target_duration_seconds" in simple.fields.direct
    assert "complete_lyrics" in simple.fields.unsupported
    assert "complete_lyrics" in planned.fields.direct
    assert "chunk_duration_ms" in planned.fields.direct
    assert _limits(planned)["composition_chunks"].maximum == 30
    assert _limits(planned)["chunk_duration"].minimum == 3
    assert _limits(planned)["chunk_duration"].maximum == 120
    assert any(
        "complete reviewed lyrics" in item.lower()
        for item in planned.input_guidance.high_value_materials
    )

    provider_only_keys = {
        "audio_reference",
        "audio_conditioning",
        "inpainting",
        "music_upload_plan_extraction",
        "video_to_music",
    }
    for passport in (simple, planned):
        capabilities = _capabilities(passport)
        assert provider_only_keys <= set(capabilities)
        for key in provider_only_keys:
            item = capabilities[key]
            assert item.provider_capability_status == "DOCUMENTED_AVAILABLE_OTHER_ROUTE"
            assert item.product_support_status in {"PROVIDER_ONLY", "GATED"}
            assert item.product_support_status != "AVAILABLE"
            assert item.evidence_grade == "G1_DOCUMENTED"

    simple_live = next(item for item in simple.current_evidence if item.grade == "G3_LIVE_PIPELINE")
    planned_live = next(item for item in planned.current_evidence if item.grade == "G3_LIVE_PIPELINE")
    assert "30.024" in simple_live.summary
    assert "200.04" in planned_live.summary
    assert "user acceptance" in simple_live.boundary
    assert "audible lyric accuracy" in planned_live.boundary


def test_music_model_passport_api_is_read_only_and_matches_registry() -> None:
    with TestClient(main.app) as client:
        response = client.get("/api/music-model-passports")
        mutation = client.post("/api/music-model-passports", json={})

    assert response.status_code == 200
    assert mutation.status_code == 405
    payload = response.json()
    assert payload["registry_version"] == REGISTRY_VERSION
    assert len(payload["passports"]) == 3
    routes = {item["route_id"]: item for item in payload["passports"]}
    assert routes["minimax.music-3.0.text-lyrics"]["model_id"] == "music-3.0"
    assert routes["eleven.music_v2.simple-prompt"]["model_id"] == "music_v2"
    assert routes["eleven.music_v2.composition-plan"]["model_id"] == "music_v2"
    assert all(item["source_urls"] for item in payload["passports"])
