"""Zero-network contracts for user-led lyric changes and generation lineage."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.agent_engine import OpenAIAgentEngine
from app.backend.music_director.generation import GenerationPreflightError
from app.backend.music_director.generation_projection import compile_generation_projection
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeProject,
    UserRevisionBasis,
)
from app.backend.music_director.revision_source import (
    has_authorized_source_lineage,
    source_for_user_revision,
)
from app.backend.music_director.revision_manifest import (
    RevisionManifestNoEffectError,
    build_change_manifest,
    interpret_user_revision,
)
from app.backend.music_director.service import (
    InvalidRunStateError,
    MusicDirectorService,
    UserRevisionNoEffectError,
)


PROJECT_ID = "00000000-0000-0000-0000-000000002201"
PARENT_ID = "00000000-0000-0000-0000-000000002202"
CHILD_ID = "00000000-0000-0000-0000-000000002203"
NOW = datetime(2026, 8, 10, tzinfo=timezone.utc)


def _source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="日常回声",
        inspiration="一首用下班、晚餐和空座位描写分开以后仍未适应的原创中文歌",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=90,
        vocals="vocal",
        lyrics_language="中文",
    )


def _basis(
    *,
    instruction: str,
    replacement_lyrics: str | None,
    scope: str = "lyrics",
    section_names: tuple[str, ...] = (),
) -> UserRevisionBasis:
    payload = {
        "scope": scope,
        "instruction": instruction,
        "section_names": list(section_names),
        "replacement_lyrics": replacement_lyrics,
    }
    selection_sha256 = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return UserRevisionBasis(**payload, selection_sha256=selection_sha256)


def _project_with_user_lyric_child(*, replacement_lyrics: str | None) -> tuple[CreativeProject, object]:
    source = _source()
    parent = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=PARENT_ID,
        source_revision=1,
    )
    basis = _basis(
        instruction="把歌词改得更像真实城市生活里的细节，不要泛泛而谈。",
        replacement_lyrics=replacement_lyrics,
    )
    child_source = source_for_user_revision(parent.source_snapshot, basis)
    child = parent.model_copy(
        update={
            "id": CHILD_ID,
            "parent_run_id": parent.id,
            "run_purpose": "user_refinement",
            "revision_basis": basis,
            "revision_instruction": basis.instruction,
            "source_snapshot": child_source,
        }
    )
    project = CreativeProject(
        id=PROJECT_ID,
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=source,
        runs=[parent, child],
        selected_run_id=child.id,
    )
    return project, child


def test_explicit_user_lyric_replacement_is_a_valid_generation_source_derivative() -> None:
    project, child = _project_with_user_lyric_child(
        replacement_lyrics="[主歌]\n末班车停在楼下\n我还是多按了一层电梯\n\n[副歌]\n餐桌只摆一副碗筷",
    )

    assert has_authorized_source_lineage(project, child)
    preview = compile_generation_projection(
        project=project,
        run=child,
        adapter="minimax_music",
        model_id="music-3.0",
        duration_mode="custom",
        duration_ms=90_000,
        max_cost_usd=None,
    )
    assert preview.projection.adapter == "minimax_music"


def test_agent_lyric_rewrite_clears_an_old_exact_seed_instead_of_locking_it() -> None:
    source = _source().model_copy(
        update={"lyrics_seed": "[主歌]\n旧句子", "lyrics_fidelity": "preserve_exact"}
    )
    basis = _basis(
        instruction="把文字改得更口语、更像真实生活。",
        replacement_lyrics=None,
    )

    derived = source_for_user_revision(source, basis)
    assert derived.lyrics_seed is None
    assert derived.lyrics_fidelity == "preserve_meaning"


def test_agent_lyric_rewrite_contract_requires_a_material_sung_line_change() -> None:
    engine = OpenAIAgentEngine(model="test-model", runner=lambda *_: None)
    specs = engine._stage_specs(
        _source(),
        revision_context={
            "user_plan_refinement": {
                "scope": "lyrics",
                "instruction": "让歌词更像真实生活。",
                "replacement_lyrics": None,
            }
        },
    )
    compiler_instructions = next(
        instructions for name, instructions, _, _ in specs if name == "Music Compiler"
    )

    assert "MUST replace material sung lyric lines" in compiler_instructions
    assert "At least one vocal line must be concretely different" in compiler_instructions


def test_unrelated_source_mutation_still_cannot_reach_a_provider_projection() -> None:
    project, child = _project_with_user_lyric_child(
        replacement_lyrics="[主歌]\n末班车停在楼下\n我还是多按了一层电梯",
    )
    tampered = child.model_copy(
        update={"source_snapshot": child.source_snapshot.model_copy(update={"title": "not lineage"})}
    )
    project.runs[-1] = tampered

    assert not has_authorized_source_lineage(project, tampered)
    with pytest.raises(GenerationPreflightError, match="authorized project lineage") as exc:
        compile_generation_projection(
            project=project,
            run=tampered,
            adapter="minimax_music",
            model_id="music-3.0",
            duration_mode="custom",
            duration_ms=90_000,
            max_cost_usd=None,
        )
    assert exc.value.code == "SOURCE_SNAPSHOT_MISMATCH"


def test_copying_current_lyrics_as_a_replacement_is_rejected_before_a_new_run() -> None:
    source = _source()
    parent = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=PARENT_ID,
        source_revision=1,
    )
    current = "\n".join(
        f"[{section.name}]\n" + "\n".join(section.lyrics)
        for section in parent.outputs.song_plan.sections
        if section.section_type == "vocal" and section.lyrics
    )
    basis = _basis(
        instruction="让这些歌词更贴近日常生活。",
        replacement_lyrics=current,
    )

    with pytest.raises(InvalidRunStateError, match="完全相同"):
        MusicDirectorService._validate_user_lyric_change_request(parent, basis)


def test_agent_lyric_rewrite_cannot_be_marked_succeeded_without_any_line_change() -> None:
    project, child = _project_with_user_lyric_child(replacement_lyrics=None)
    parent = project.runs[0]
    assert isinstance(child.revision_basis, UserRevisionBasis)

    with pytest.raises(UserRevisionNoEffectError, match="没有任何实际变化"):
        MusicDirectorService._assert_user_lyric_revision_changed(
            parent,
            child,
            child.revision_basis,
        )


def test_overall_user_revision_cannot_be_marked_succeeded_without_a_text_plan_diff() -> None:
    source = _source()
    parent = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=PARENT_ID,
        source_revision=1,
    )
    basis = _basis(
        scope="overall",
        instruction="让中段的情绪推进更明确，但保留开头的克制。",
        replacement_lyrics=None,
    )
    child = parent.model_copy(update={"id": CHILD_ID})

    with pytest.raises(UserRevisionNoEffectError, match="没有任何可验证的文字方案变化"):
        MusicDirectorService._build_user_revision_effect(parent, child, basis)


def test_arrangement_user_revision_records_only_the_requested_section_change() -> None:
    source = _source()
    parent = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=PARENT_ID,
        source_revision=1,
    )
    section = parent.outputs.arrangement[0]
    changed_section = section.model_copy(
        update={"sound_actions": [*section.sound_actions, "在结尾保留两拍呼吸"]}
    )
    child = parent.model_copy(
        update={
            "id": CHILD_ID,
            "outputs": parent.outputs.model_copy(
                update={"arrangement": [changed_section, *parent.outputs.arrangement[1:]]}
            ),
        }
    )
    basis = _basis(
        scope="arrangement",
        instruction="让开头结束时更有一口呼吸，再进入下一段。",
        section_names=(section.name,),
        replacement_lyrics=None,
    )

    effect = MusicDirectorService._build_user_revision_effect(parent, child, basis)

    assert effect.changed_fields == [f"{section.name} 的段落编曲"]
    assert effect.scope == "arrangement"


def test_feedback_interpretation_is_deterministic_and_never_claims_audio_diagnosis() -> None:
    basis = _basis(
        scope="overall",
        instruction="歌词不贴合现实，保留目前的克制，但让副歌更有记忆点。",
        replacement_lyrics=None,
    )

    first = interpret_user_revision(basis)
    second = interpret_user_revision(basis)

    assert first == second
    assert first.audio_evidence_status == "NOT_LISTENED"
    assert first.evidence_boundary == "USER_TEXT_INTERPRETATION_ONLY"
    assert any(item.text == "保留目前的克制" for item in first.keep)
    assert {item.target_surface for item in first.change_targets} >= {
        "lyrics",
        "composition",
    }


def test_overall_revision_cannot_count_an_unrelated_field_as_user_change() -> None:
    source = _source()
    parent = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=PARENT_ID,
        source_revision=1,
    )
    basis = _basis(
        scope="overall",
        instruction="歌词不贴合现实，保留目前的克制。",
        replacement_lyrics=None,
    )
    interpretation = interpret_user_revision(basis)
    unrelated_brief = parent.outputs.creative_brief.model_copy(
        update={"narrative": parent.outputs.creative_brief.narrative + " 补充城市灯光。"}
    )
    child = parent.model_copy(
        update={
            "id": CHILD_ID,
            "outputs": parent.outputs.model_copy(update={"creative_brief": unrelated_brief}),
        }
    )

    with pytest.raises(RevisionManifestNoEffectError, match="演唱歌词"):
        build_change_manifest(parent, child, basis, interpretation)


def test_lyric_manifest_shows_real_sung_line_delta_without_audio_claim() -> None:
    source = _source()
    parent = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=PARENT_ID,
        source_revision=1,
    )
    assert parent.outputs.song_plan is not None
    original_section = parent.outputs.song_plan.sections[0]
    revised_section = original_section.model_copy(
        update={
            "lyrics": [
                "末班车停在楼下，我还是多按了一层电梯",
                *original_section.lyrics[1:],
            ]
        }
    )
    revised_plan = parent.outputs.song_plan.model_copy(
        update={
            "sections": [revised_section, *parent.outputs.song_plan.sections[1:]]
        }
    )
    child = parent.model_copy(
        update={
            "id": CHILD_ID,
            "outputs": parent.outputs.model_copy(update={"song_plan": revised_plan}),
        }
    )
    basis = _basis(
        scope="lyrics",
        instruction="歌词不贴合现实，改成下班路上真实的动作，保留克制。",
        replacement_lyrics=None,
    )

    manifest = build_change_manifest(parent, child, basis, interpret_user_revision(basis))

    assert [delta.target_surface for delta in manifest.applied] == ["lyrics"]
    assert manifest.applied[0].before_sha256 != manifest.applied[0].after_sha256
    assert manifest.audio_evidence_status == "NOT_LISTENED"
    assert manifest.evidence_boundary == "TEXT_PLAN_DELTA_ONLY"
