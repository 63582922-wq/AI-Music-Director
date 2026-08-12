"""Offline contracts for the two bounded creative capability packs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from app.backend.music_director.creative_skill_packs import (
    select_creative_skill_packs,
    skill_pack_prompt,
    validate_skill_pack_outputs,
)
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation_projection import (
    compile_input_brief,
    compile_generation_projection,
    compile_music_generation_intent,
)
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeProject,
    HookDynamicEvidence,
    LyricRealityEvidence,
    UserRevisionBasis,
)


def _source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="晚归",
        inspiration="一首中文人声歌，写下班后回到空房间、餐桌上的冷咖啡和没关的玄关灯。",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=120,
    )


def _basis(instruction: str, scope: str = "lyrics") -> UserRevisionBasis:
    payload = {"scope": scope, "instruction": instruction, "section_names": [], "replacement_lyrics": None}
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return UserRevisionBasis(**payload, selection_sha256=digest)


def test_real_lyric_feedback_activates_only_lyric_reality_pack() -> None:
    packs = select_creative_skill_packs(
        _source(), user_revision_basis=_basis("歌词不贴现实，别再写命运和光，写真实生活细节。")
    )

    assert [pack.id for pack in packs] == ["lyric_reality_v1"]
    assert "lyric_reality" in skill_pack_prompt(packs)
    assert packs[0].provider_requirement_id == "skill-lyric-reality-v1"


def test_dynamic_feedback_requires_hook_and_measurable_section_contrast() -> None:
    packs = select_creative_skill_packs(
        _source(), user_revision_basis=_basis("副歌太平也记不住，要有一次留白后再释放。", "overall")
    )
    assert [pack.id for pack in packs] == ["hook_dynamic_v1"]
    run = HeuristicMusicEngine().direct("pack-run", _source())
    outputs = run.outputs.model_copy(
        update={
            "hook_dynamic": HookDynamicEvidence(
                hook_entry_section="副歌", hook_return_section="副歌", contrast_section="桥段",
                contrast_mechanism="桥段减去鼓与低频，留下人声呼吸。",
                release_mechanism="最后副歌恢复鼓组、低频与和声，让 Hook 回归。",
            )
        }
    )
    validate_skill_pack_outputs(packs, outputs)
    with pytest.raises(ValueError, match="HookDynamic"):
        validate_skill_pack_outputs(packs, outputs.model_copy(update={"hook_dynamic": None}))


def test_skill_commitments_become_provider_intent_requirements() -> None:
    source = _source()
    packs = select_creative_skill_packs(
        source, user_revision_basis=_basis("歌词不贴现实，副歌太平没有记忆点，要有留白后释放。", "lyrics")
    )
    baseline = HeuristicMusicEngine().direct("project-pack", source)
    outputs = baseline.outputs.model_copy(update={
        "lyric_reality": LyricRealityEvidence(
            factual_anchors=["下班后回到空房间"], scene_anchors=["餐桌上的冷咖啡"],
            avoid_abstractions=["命运和光"], hook_grounding="副歌回到没关的玄关灯。",
        ),
        "hook_dynamic": HookDynamicEvidence(
            hook_entry_section="副歌", hook_return_section="最后副歌", contrast_section="桥段",
            contrast_mechanism="桥段抽掉鼓组和低频。", release_mechanism="最后副歌回归鼓组与和声。",
        ),
    })
    run = baseline.model_copy(update={"creative_skill_packs": packs, "outputs": outputs})
    project = CreativeProject(
        id="project-pack", revision=1, source=source, runs=[run],
        selected_run_id=run.id,
        created_at=datetime(2026, 8, 12, tzinfo=timezone.utc),
        updated_at=datetime(2026, 8, 12, tzinfo=timezone.utc),
    )
    intent = compile_music_generation_intent(
        compile_input_brief(project, run),
        run,
    )
    requirements = {item.id: item for item in intent.requirements}
    assert requirements["skill-lyric-reality-v1"].criticality == "MUST"
    assert requirements["skill-hook-dynamic-v1"].statement.startswith("Make the core hook")
    projection = compile_generation_projection(
        project=project, run=run, adapter="eleven_music", duration_ms=120_000,
        max_cost_usd=Decimal("1.00"),
    )
    coverage = {item.intent_path: item for item in projection.projection.intent_coverage}
    assert coverage["requirements[skill-lyric-reality-v1]"].status == "COMPILED"
    assert coverage["requirements[skill-hook-dynamic-v1]"].status == "COMPILED"
