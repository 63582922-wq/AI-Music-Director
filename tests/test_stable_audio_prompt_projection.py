"""Focused, zero-network contract tests for the Stable Audio prompt compiler."""

from __future__ import annotations

import pytest

import app.backend.music_director.generation_projection as projection_module
from app.backend.music_director.generation import GenerationPreflightError
from app.backend.music_director.generation_projection import (
    compile_generation_projection,
)
from app.backend.music_director.models import WorkOrderConstraint
from tests.test_generation_projection import (
    NOW,
    _frozen_project_and_run,
    _instrumental_request,
)


UNMAPPED_ACTION = "UNMAPPED_ACTION_WITH_NO_MUSICAL_AXIS"


def _long_but_valid_stable_fixture():
    project, run = _frozen_project_and_run(_instrumental_request())
    assert run.outputs.generation_package is not None
    assert run.outputs.sound_plan is not None

    old_tail_sentinel = "LEGACY_FULL_INTENT_TAIL_MUST_NOT_REACH_STABLE"
    long_summary = (
        "A restrained original instrumental direction with deliberate contrast; "
        * 60
    ) + old_tail_sentinel
    package = run.outputs.generation_package.model_copy(
        update={"prompt_en": long_summary}
    )

    unsplittable_avoid = "UNSPLITTABLE_AVOID_" + ("X" * 500)
    sound_plan = run.outputs.sound_plan.model_copy(
        update={"avoid": [*run.outputs.sound_plan.avoid, unsplittable_avoid]}
    )
    first_section = run.outputs.arrangement[0].model_copy(
        update={
            "sound_actions": [
                *run.outputs.arrangement[0].sound_actions,
                UNMAPPED_ACTION,
            ]
        }
    )
    outputs = run.outputs.model_copy(
        update={
            "generation_package": package,
            "sound_plan": sound_plan,
            "arrangement": [first_section, *run.outputs.arrangement[1:]],
        }
    )
    changed_run = run.model_copy(update={"outputs": outputs})
    changed_project = project.model_copy(
        update={"runs": [changed_run], "selected_run_id": changed_run.id}
    )
    return changed_project, changed_run, old_tail_sentinel, unsplittable_avoid


def test_stable_prompt_is_deterministic_bounded_and_uses_complete_units() -> None:
    project, run, old_tail_sentinel, unsplittable_avoid = (
        _long_but_valid_stable_fixture()
    )

    first = compile_generation_projection(
        project=project,
        run=run,
        adapter="stable_audio",
        duration_ms=60_000,
        now=NOW,
    )
    second = compile_generation_projection(
        project=project,
        run=run,
        adapter="stable_audio",
        duration_ms=60_000,
        now=NOW,
    )

    projection = first.projection
    prompt = projection.payload["prompt"]
    assert isinstance(prompt, str)
    assert projection.payload_bytes == second.projection.payload_bytes
    assert projection.payload_sha256 == second.projection.payload_sha256
    assert len(prompt) <= projection_module._STABLE_AUDIO_PROMPT_MAX_CHARACTERS
    assert projection.external_requests == 0
    assert projection.repository_writes == 0
    assert projection.credential_reads == 0

    for label in (
        "Mode:",
        "Type:",
        "Mood:",
        "Primary instruments:",
        "Tempo:",
        "Tonality:",
        "Motif:",
        "Dynamic arc:",
        "Space/mix:",
        "Form energy:",
        "Avoid:",
    ):
        assert label in prompt
    assert f"{first.intent.identity.bpm} BPM" in prompt
    assert first.intent.identity.key_mode in prompt
    assert old_tail_sentinel not in prompt
    assert unsplittable_avoid not in prompt
    assert unsplittable_avoid[:80] not in prompt
    assert "..." not in prompt
    assert "…" not in prompt
    assert all(
        line.endswith((".", "。", "！", "？", "!", "?", ";", "；"))
        for line in prompt.splitlines()
    )


def test_stable_coverage_and_lineage_report_approximations_and_omissions() -> None:
    project, run, _, _ = _long_but_valid_stable_fixture()
    preview = compile_generation_projection(
        project=project,
        run=run,
        adapter="stable_audio",
        duration_ms=60_000,
        now=NOW,
    )
    projection = preview.projection
    by_path = {item.intent_path: item for item in projection.intent_coverage}

    assert projection.projection_loss.blocking_paths == ()
    assert by_path["target_duration_ms"].status == "DIRECT"
    assert by_path["target_duration_ms"].provider_paths == ("duration",)
    assert by_path["identity.genre"].status in {"COMPILED", "APPROXIMATE"}
    assert by_path["identity.instrumentation"].status in {
        "COMPILED",
        "APPROXIMATE",
    }
    assert by_path["sound.motif"].status in {"COMPILED", "APPROXIMATE"}

    action_items = [
        item
        for item in projection.intent_coverage
        if item.intent_path.endswith(".sound_actions")
    ]
    energy_items = [
        item
        for item in projection.intent_coverage
        if item.intent_path.endswith(".energy")
    ]
    assert action_items and energy_items
    assert all(item.status == "APPROXIMATE" for item in action_items)
    assert all(item.budget_outcome == "compressed" for item in action_items)
    assert all(item.status == "COMPILED" for item in energy_items)
    assert {item.intent_path for item in action_items}.issubset(
        set(projection.projection_loss.approximate_paths)
    )
    assert {item.intent_path for item in action_items}.issubset(
        set(projection.projection_loss.compressed_paths)
    )

    unmapped_path = "sections[section-01].sound_actions[2]"
    assert by_path[unmapped_path].status == "UNSUPPORTED"
    assert by_path[unmapped_path].budget_outcome == "dropped"
    assert unmapped_path in projection.projection_loss.unsupported_paths
    assert unmapped_path in projection.projection_loss.dropped_paths

    unsplittable = next(
        value
        for value in preview.intent.sound.avoid
        if value.startswith("UNSPLITTABLE_AVOID_")
    )
    for collection_path, values in (
        ("prohibited", preview.intent.prohibited),
        ("sound.avoid", preview.intent.sound.avoid),
    ):
        index = tuple(values).index(unsplittable)
        item_path = f"{collection_path}[{index}]"
        assert by_path[item_path].status == "UNSUPPORTED"
        assert by_path[item_path].budget_outcome == "dropped"
    assert by_path["prohibited[0]"].status == "COMPILED"

    optional_requirement_paths = {
        f"requirements[{requirement.id}]"
        for requirement in preview.intent.requirements
        if requirement.enforcement_surface == "provider_creative"
        and requirement.criticality == "SHOULD"
    }
    assert optional_requirement_paths
    assert optional_requirement_paths.issubset(
        set(projection.projection_loss.unsupported_paths)
    )
    assert optional_requirement_paths.issubset(
        set(projection.projection_loss.dropped_paths)
    )
    assert "requirements[originality-safety]" not in by_path

    prompt_lineage = next(
        item for item in projection.field_lineage if item.provider_path == "prompt"
    )
    assert prompt_lineage.transform == "approximate"
    assert "complete semantic units" in prompt_lineage.note
    assert "dropped" in prompt_lineage.note
    assert "intent.identity.genre" in prompt_lineage.source_paths
    assert "intent.prohibited[0]" in prompt_lineage.source_paths
    assert f"intent.{unmapped_path}" not in prompt_lineage.source_paths
    assert all(
        item.transform == "direct"
        for item in projection.field_lineage
        if item.provider_path != "prompt"
    )


def test_stable_fails_locally_instead_of_clipping_non_approximable_must() -> None:
    project, run = _frozen_project_and_run(_instrumental_request())
    assert run.work_order is not None
    oversized_constraint = WorkOrderConstraint(
        id="exact-unsplittable-provider-fact",
        statement="EXACT_PROVIDER_FACT_" + ("Z" * 1_150),
        category="fact",
        source="user",
        rationale="This exact source fact must not be clipped by a provider compiler.",
    )
    work_order = run.work_order.model_copy(
        update={
            "hard_constraints": [
                *run.work_order.hard_constraints,
                oversized_constraint,
            ]
        }
    )
    changed_run = run.model_copy(update={"work_order": work_order})
    changed_project = project.model_copy(
        update={"runs": [changed_run], "selected_run_id": changed_run.id}
    )

    with pytest.raises(GenerationPreflightError) as caught:
        compile_generation_projection(
            project=changed_project,
            run=changed_run,
            adapter="stable_audio",
            duration_ms=60_000,
            now=NOW,
        )

    assert caught.value.code == "STABLE_AUDIO_PROMPT_BUDGET_EXCEEDED"
