"""Pure M1 provider-neutral intent and provider projection contracts.

These tests do not construct a repository, read provider credentials, or use
an HTTP transport.  The only provider request builders exercised are the
existing zero-network production preflight compilers.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest

import app.backend.music_director.generation_projection as projection_module
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import (
    GenerationPreflightError,
    canonical_json_bytes,
    canonical_sha256,
)
from app.backend.music_director.generation_projection import (
    compile_generation_projection,
)
from app.backend.music_director.mureka_music_adapter import (
    MUREKA_COMPILER_VERSION,
    MUREKA_MAX_PROMPT_CHARACTERS,
    MUREKA_MAX_PROMPT_UTF8_BYTES,
)
from app.backend.music_director.models import (
    ArrangementSection,
    CreateProjectRequest,
    CreativeProject,
    CreativeSourceAsset,
    DirectionRun,
    GenerationQuote,
)


PROJECT_ID = "00000000-0000-0000-0000-000000000801"
RUN_ID = "00000000-0000-0000-0000-000000000802"
NOW = datetime(2026, 8, 2, 4, 0, tzinfo=timezone.utc)


def _instrumental_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Quiet Signal",
        inspiration="从雨后空旷街道的微光出发，创作克制但不消沉的原创器乐作品",
        creation_mode="instrumental_music",
        intent="原创器乐歌曲",
        target_duration_seconds=60,
        vocals="instrumental",
        reference_notes="保留空旷和呼吸感，不引用任何现有作品",
    )


def _vocal_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Window Signal",
        inspiration="一首关于深夜城市里仍能辨认彼此信号的原创中文人声歌曲",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        target_duration_seconds=90,
        vocals="vocal",
        lyrics_language="中文",
        vocal_direction="主歌克制贴耳，副歌舒展但不要喊唱",
    )


def _text_source() -> CreativeSourceAsset:
    extracted = "雨停后，玻璃上的灯影没有立刻消失。"
    original = extracted.encode("utf-8")
    return CreativeSourceAsset(
        id="00000000-0000-0000-0000-000000000803",
        project_id=PROJECT_ID,
        revision_added=1,
        filename="note.txt",
        relative_path="sources/note.txt",
        sha256=hashlib.sha256(original).hexdigest(),
        media_type="text/plain",
        kind="text",
        creative_use="meaning",
        fidelity="preserve_meaning",
        user_note="只保留雨停之后仍有余韵的关系",
        size_bytes=len(original),
        analysis_status="READY_TEXT",
        analysis_boundary="Local UTF-8 extraction; no model inference",
        extraction_method="utf-8",
        extracted_text=extracted,
        extracted_text_sha256=hashlib.sha256(original).hexdigest(),
        created_at=NOW,
    )


def _frozen_project_and_run(
    request: CreateProjectRequest,
    *,
    sources: list[CreativeSourceAsset] | None = None,
) -> tuple[CreativeProject, DirectionRun]:
    assets = sources or []
    run = HeuristicMusicEngine().direct(
        PROJECT_ID,
        request,
        run_id=RUN_ID,
        source_revision=1,
        source_assets=assets,
    )
    project = CreativeProject(
        id=PROJECT_ID,
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request.model_copy(deep=True),
        source_assets=[asset.model_copy(deep=True) for asset in assets],
        runs=[run.model_copy(deep=True)],
        selected_run_id=run.id,
    )
    return project, project.runs[0]


def test_provider_neutral_intent_preserves_reviewed_meter_prose() -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    assert run.outputs.music_dna is not None
    reviewed_meter = (
        "4/4 with a half-time log drum feel and 16th-note shaker and hat "
        "interplay; light 3-3-2 bell or conga punctuation over the top for "
        "Afro phrasing."
    )
    assert len(reviewed_meter) > 120
    run.outputs.music_dna.meter = reviewed_meter

    input_brief = projection_module.compile_input_brief(project, run)
    intent = projection_module.compile_music_generation_intent(input_brief, run)

    assert intent.identity.meter == reviewed_meter


def test_eleven_instrumental_projection_is_deterministic_and_payload_hash_is_not_auth_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, run = _frozen_project_and_run(
        _instrumental_request(),
        sources=[_text_source()],
    )
    calls = 0
    production_compiler = projection_module.compile_generation_preflight_from_intent

    def compile_spy(**kwargs):
        nonlocal calls
        calls += 1
        return production_compiler(**kwargs)

    monkeypatch.setattr(
        projection_module,
        "compile_generation_preflight_from_intent",
        compile_spy,
    )

    first = compile_generation_projection(
        project=project,
        run=run,
        adapter="eleven_music",
        model_id="music_v2",
        duration_ms=60_000,
        max_cost_usd="0.20",
        now=NOW,
    )
    second = compile_generation_projection(
        project=project,
        run=run,
        adapter="eleven_music",
        model_id="music_v2",
        duration_ms=60_000,
        max_cost_usd="0.20",
        now=NOW,
    )

    assert calls == 2
    assert first.input_brief == second.input_brief
    assert first.intent == second.intent
    assert first.projection.payload_bytes == second.projection.payload_bytes
    assert first.projection.payload_sha256 == second.projection.payload_sha256
    assert first.projection.payload_bytes == canonical_json_bytes(
        first.projection.payload
    )
    assert first.projection.payload_sha256 == hashlib.sha256(
        first.projection.payload_bytes
    ).hexdigest()

    projection = first.projection
    assert projection.route == "eleven_music.composition_plan"
    assert projection.projection_mode == "EXACT_LOCAL_PREVIEW"
    assert projection.payload["model_id"] == "music_v2"
    plan = projection.payload["composition_plan"]
    assert isinstance(plan, dict)
    chunks = plan["chunks"]
    assert sum(chunk["duration_ms"] for chunk in chunks) == 60_000
    assert all("{instrumental}" in chunk["text"] for chunk in chunks)
    assert not {
        "model",
        "stream",
        "audio_setting",
        "lyrics_optimizer",
        "lyrics",
    } & set(projection.payload)

    # The source is traceable but its bytes/text are not silently transferred.
    assert len(first.input_brief.sources) == 1
    assert first.input_brief.sources[0].provider_transfer == "NOT_TRANSFERRED"
    assert first.input_brief.sources[0].semantic_role == "meaning"
    assert first.input_brief.sources[0].extracted_text_sha256 is not None
    assert first.input_brief.sources[0].asset_id in " ".join(
        first.intent.evidence_refs
    )

    authorization_binding = canonical_sha256(
        {
            "project_id": project.id,
            "run_id": run.id,
            "billing_mode": "metered_usd",
            "provider_payload": projection.payload,
        }
    )
    assert projection.authorization_request_sha256 is None
    assert projection.payload_sha256 != authorization_binding
    assert projection.hash_boundary == (
        "PAYLOAD_ONLY_NOT_GENERATION_JOB_AUTHORIZATION_BINDING"
    )
    assert projection.credential_reads == 0
    assert projection.repository_writes == 0
    assert projection.external_requests == 0
    quote = GenerationQuote(**projection.billing.as_generation_quote_kwargs())
    assert quote.billing_mode == "metered_usd"
    assert quote.rate_usd_per_minute == 0.15


def test_eleven_vocal_uses_composition_plan_and_preserves_reviewed_lyrics() -> None:
    project, run = _frozen_project_and_run(_vocal_request())

    preview = compile_generation_projection(
        project=project,
        run=run,
        adapter="eleven_music",
        duration_ms=90_000,
        max_cost_usd="0.30",
        now=NOW,
    )

    projection = preview.projection
    assert projection.route == "eleven_music.composition_plan"
    assert projection.duration_contract == "exact_requested"
    assert projection.lyrics_sha256 is not None
    assert "composition_plan" in projection.payload
    assert "prompt" not in projection.payload
    assert "music_length_ms" not in projection.payload
    assert not {
        "model",
        "stream",
        "audio_setting",
        "lyrics_optimizer",
        "lyrics",
        "is_instrumental",
    } & set(projection.payload)

    plan = projection.payload["composition_plan"]
    assert isinstance(plan, dict)
    chunks = plan["chunks"]
    assert isinstance(chunks, list) and chunks
    assert sum(chunk["duration_ms"] for chunk in chunks) == 90_000
    emitted = "\n".join(chunk["text"] for chunk in chunks)
    assert run.outputs.song_plan is not None
    for section in run.outputs.song_plan.sections:
        assert all(line in emitted for line in section.lyrics)

    contract = preview.intent.lyrics_contract
    assert preview.intent.vocal_decision == "required"
    assert contract.decision == "reviewed_song_plan"
    assert contract.song_plan_sha256 is not None
    assert contract.provider_rewrite_allowed is False
    assert {item.provider_path for item in projection.field_lineage}.issuperset(
        {
            "composition_plan.chunks[*].text",
            "composition_plan.chunks[*].duration_ms",
            "composition_plan.chunks[*].positive_styles",
            "composition_plan.chunks[*].negative_styles",
        }
    )


def test_eleven_moves_speaker_labels_to_vocal_styles_before_lyric_validation() -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    assert run.outputs.song_plan is not None
    rewritten_sections = []
    expected_sung_lines: list[str] = []
    for index, section in enumerate(run.outputs.song_plan.sections):
        rewritten_lines = [
            ("男：" if (index + line_index) % 2 == 0 else "女：") + line
            for line_index, line in enumerate(section.lyrics)
        ]
        expected_sung_lines.extend(
            line.split("：", 1)[1] for line in rewritten_lines
        )
        rewritten_sections.append(
            section.model_copy(update={"lyrics": rewritten_lines})
        )
    song_plan = run.outputs.song_plan.model_copy(
        update={"sections": rewritten_sections}
    )
    outputs = run.outputs.model_copy(update={"song_plan": song_plan})
    labeled_run = run.model_copy(update={"outputs": outputs})
    labeled_project = project.model_copy(
        update={"runs": [labeled_run], "selected_run_id": labeled_run.id}
    )

    preview = compile_generation_projection(
        project=labeled_project,
        run=labeled_run,
        adapter="eleven_music",
        duration_ms=90_000,
        max_cost_usd="0.30",
        now=NOW,
    )

    plan = preview.projection.payload["composition_plan"]
    assert isinstance(plan, dict)
    emitted = "\n".join(chunk["text"] for chunk in plan["chunks"])
    assert all(line in emitted for line in expected_sung_lines)
    assert "男：" not in emitted
    assert "女：" not in emitted
    assert any(
        "never sing role labels" in style
        for chunk in plan["chunks"]
        for style in chunk["positive_styles"]
    )
    assert preview.intent.lyrics.song_plan_sha256 == canonical_sha256(
        song_plan.model_dump(mode="json")
    )
    assert any(
        line.startswith(("男：", "女："))
        for section in preview.intent.lyrics.sections
        for line in section.lyrics
    )
    assert preview.projection.lyrics_sha256 is not None


def test_common_chinese_genre_is_compiled_at_the_eleven_adapter_boundary() -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    assert run.outputs.music_dna is not None
    chinese_music_dna = run.outputs.music_dna.model_copy(
        update={"genre": "另类摇滚"}
    )
    chinese_outputs = run.outputs.model_copy(
        update={"music_dna": chinese_music_dna}
    )
    chinese_run = run.model_copy(update={"outputs": chinese_outputs})
    chinese_project = project.model_copy(update={"runs": [chinese_run]})

    preview = compile_generation_projection(
        project=chinese_project,
        run=chinese_run,
        adapter="eleven_music",
        duration_ms=90_000,
        max_cost_usd="0.30",
        now=NOW,
    )

    genre_coverage = next(
        item
        for item in preview.projection.intent_coverage
        if item.intent_path == "identity.genre"
    )
    assert genre_coverage.status == "COMPILED"
    plan = preview.projection.payload["composition_plan"]
    assert isinstance(plan, dict)
    first_chunk = plan["chunks"][0]
    assert any(
        "alternative rock" in style
        for style in first_chunk["positive_styles"]
    )


def test_eleven_normalizes_typographic_punctuation_in_english_genre() -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    assert run.outputs.music_dna is not None
    rich_genre = (
        "Intimate acoustic-led vocal songwriting with restrained textural "
        "expansion (genre kept open — arrangements serve the ache, not a style brand)"
    )
    music_dna = run.outputs.music_dna.model_copy(
        update={
            "genre": rich_genre,
            "key_mode": "D minor / F major ambiguous — modal drift",
        }
    )
    outputs = run.outputs.model_copy(update={"music_dna": music_dna})
    revised_run = run.model_copy(update={"outputs": outputs})
    revised_project = project.model_copy(
        update={"runs": [revised_run], "selected_run_id": revised_run.id}
    )

    preview = compile_generation_projection(
        project=revised_project,
        run=revised_run,
        adapter="eleven_music",
        duration_ms=90_000,
        max_cost_usd="0.30",
        now=NOW,
    )

    genre_coverage = next(
        item
        for item in preview.projection.intent_coverage
        if item.intent_path == "identity.genre"
    )
    assert genre_coverage.status == "COMPILED"
    plan = preview.projection.payload["composition_plan"]
    assert isinstance(plan, dict)
    styles = plan["chunks"][0]["positive_styles"]
    assert any("Intimate acoustic-led vocal songwriting" in style for style in styles)
    assert all(style.isascii() for style in styles)


def test_minimax_projection_reuses_production_compiler_without_eleven_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    calls = 0
    production_compiler = (
        projection_module.compile_minimax_generation_preflight_from_intent
    )

    def compile_spy(**kwargs):
        nonlocal calls
        calls += 1
        return production_compiler(**kwargs)

    monkeypatch.setattr(
        projection_module,
        "compile_minimax_generation_preflight_from_intent",
        compile_spy,
    )

    first = compile_generation_projection(
        project=project,
        run=run,
        adapter="minimax_music",
        model_id="music-3.0",
        duration_ms=90_000,
        now=NOW,
    )
    second = compile_generation_projection(
        project=project,
        run=run,
        adapter="minimax_music",
        model_id="music-3.0",
        duration_ms=90_000,
        now=NOW,
    )

    assert calls == 2
    assert first.projection.payload_bytes == second.projection.payload_bytes
    assert first.projection.payload_sha256 == second.projection.payload_sha256
    projection = first.projection
    assert projection.route == "minimax_music.text_lyrics"
    assert projection.provider == "minimax"
    assert projection.model_id == "music-3.0"
    assert projection.duration_contract == "provider_inferred_target"
    assert projection.payload["model"] == "music-3.0"
    assert projection.payload["lyrics_optimizer"] is False
    assert isinstance(projection.payload["lyrics"], str)
    assert "Creative duration target: approximately 90 seconds" in projection.payload[
        "prompt"
    ]
    assert not {
        "model_id",
        "music_length_ms",
        "composition_plan",
        "sign_with_c2pa",
        "store_for_inpainting",
        "force_instrumental",
    } & set(projection.payload)
    assert projection.billing.billing_mode == "token_plan_quota"
    assert projection.billing.estimated_cost_usd is None
    assert projection.billing.max_cost_usd is None
    assert projection.billing.max_generation_requests == 1
    quote = GenerationQuote(**projection.billing.as_generation_quote_kwargs())
    assert quote.billing_mode == "token_plan_quota"
    assert quote.quota_statement == projection.billing.quota_statement
    assert projection.external_requests == 0


def test_minimax_ten_section_song_uses_compact_controls_and_preserves_lyrics() -> None:
    request = _vocal_request().model_copy(
        update={
            "target_duration_seconds": 300,
            "lyrics_language": "英文",
            "vocal_preference": "male_lead",
        }
    )
    project, run = _frozen_project_and_run(request)
    assert run.outputs.arrangement
    assert run.outputs.music_dna is not None
    assert run.outputs.generation_package is not None
    assert run.outputs.song_plan is not None

    action_sets = (
        ("Felt piano introduces the motif", "Analog pad fades in", "No percussion"),
        ("Acoustic guitar enters", "Lead vocal remains exposed", "Cello sustains"),
        ("Brushed drums enter softly", "Strings swell", "Guitar brightens"),
        ("Full piano and cello", "Backing vocals enter", "Arrangement builds"),
        ("Drums drop out", "Lead vocal remains exposed", "Strings fade out"),
        ("Guitar brightens", "Brushed drums re-enter", "Pad rises"),
        ("Full arrangement builds", "High harmony enters", "Dynamic peak"),
        ("Key change up a half step", "String swell", "Drums build"),
        ("Drums soften", "Strings sustain", "Backing vocals echo"),
        ("All instruments drop out", "Piano remains alone", "Room tone fades out"),
    )
    arrangement = [
        ArrangementSection(
            name=f"Section {index + 1}",
            start_seconds=index * 30,
            end_seconds=(index + 1) * 30,
            narrative_function=(
                "Preserve the emotional thread while changing density through a complete musical turn"
            ),
            energy=(0.2, 0.3, 0.45, 0.6, 0.4, 0.55, 0.65, 0.8, 0.7, 0.2)[index],
            sound_actions=list(actions),
        )
        for index, actions in enumerate(action_sets)
    ]
    music_dna = run.outputs.music_dna.model_copy(
        update={
            "genre": (
                "Intimate acoustic-led vocal songwriting with restrained textural expansion "
                "(genre label kept open — arrangements serve the ache, not a style brand)"
            ),
            "instrumentation": [
                "lead male vocal (intimate chest-to-mix register)",
                "felt piano as harmonic and melodic spine",
                "acoustic guitar for low-end body",
                "cello or low strings arriving in the back half",
                "subtle analog pad as room",
                "light brushed drums supporting pulse",
                "backing vocal layer only at the emotional peak",
            ],
            "dynamic_arc": (
                "Sustained contour rather than a single climax. Verse sections remain intimate. "
                "The bridge reaches the only full rise before the final release."
            ),
        }
    )
    package = run.outputs.generation_package.model_copy(
        update={
            "prompt_en": (
                "Create an approximately 300-second English vocal song with a male lead. "
                "Keep the absence concrete and the dynamic contour earned rather than loud. "
                "The bridge is the only full emotional rise before the arrangement steps back."
            )
        }
    )
    outputs = run.outputs.model_copy(
        update={
            "arrangement": arrangement,
            "music_dna": music_dna,
            "generation_package": package,
        }
    )
    revised_run = run.model_copy(update={"outputs": outputs})
    revised_project = project.model_copy(
        update={"runs": [revised_run], "selected_run_id": revised_run.id}
    )

    preview = compile_generation_projection(
        project=revised_project,
        run=revised_run,
        adapter="minimax_music",
        duration_ms=300_000,
        now=NOW,
    )

    prompt = preview.projection.payload["prompt"]
    lyrics = preview.projection.payload["lyrics"]
    assert isinstance(prompt, str) and len(prompt) <= 2_000
    assert isinstance(lyrics, str)
    assert preview.projection.payload["lyrics_optimizer"] is False
    for section in run.outputs.song_plan.sections:
        assert all(line in lyrics for line in section.lyrics)
    assert "Required:" not in prompt
    action_coverage = [
        item
        for item in preview.projection.intent_coverage
        if item.intent_path.endswith(".sound_actions")
    ]
    assert len(action_coverage) == 10
    assert all(item.status != "UNSUPPORTED" for item in action_coverage)
    requirement_paths = {
        item.intent_path
        for item in preview.projection.intent_coverage
        if item.intent_path.startswith("requirements[")
    }
    assert {
        "requirements[intent-fact]",
        "requirements[duration-delivery]",
        "requirements[vocal-decision]",
        "requirements[lyrics-language]",
        "requirements[vocal-preference]",
    }.issubset(requirement_paths)
    assert preview.projection.external_requests == 0


def test_mureka_projection_semantically_compresses_long_chinese_intent_locally() -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    assert run.outputs.generation_package is not None
    assert run.outputs.song_plan is not None

    long_chinese_direction = (
        "克制的城市夜色逐步转为明亮但不喊唱的副歌，保留呼吸、留白与动态反差；"
        * 100
    )
    generation_package = run.outputs.generation_package.model_copy(
        update={
            "prompt_zh": long_chinese_direction,
            "prompt_en": "",
        }
    )
    lyric_sentinel = "只属于独立歌词字段的长句"
    song_sections = [
        section.model_copy(
            update={
                "lyrics": [
                    lyric_sentinel + "，" + ("雨后灯影仍在" * 80)
                    for _line in section.lyrics
                ]
            }
        )
        for section in run.outputs.song_plan.sections
    ]
    song_plan = run.outputs.song_plan.model_copy(update={"sections": song_sections})
    outputs = run.outputs.model_copy(
        update={
            "generation_package": generation_package,
            "song_plan": song_plan,
        }
    )
    long_run = run.model_copy(update={"outputs": outputs})
    long_project = project.model_copy(
        update={"runs": [long_run], "selected_run_id": long_run.id}
    )

    first = compile_generation_projection(
        project=long_project,
        run=long_run,
        adapter="mureka_music",
        duration_ms=90_000,
        now=NOW,
    )
    second = compile_generation_projection(
        project=long_project,
        run=long_run,
        adapter="mureka_music",
        duration_ms=90_000,
        now=NOW,
    )

    projection = first.projection
    prompt = projection.payload["prompt"]
    lyrics = projection.payload["lyrics"]
    assert isinstance(prompt, str)
    assert isinstance(lyrics, str)
    assert projection.compiler_version == MUREKA_COMPILER_VERSION
    assert projection.route == "mureka_music.text_lyrics"
    assert projection.payload["n"] == 2
    assert projection.billing.max_paid_outputs == 2
    assert projection.billing.pricing_source_url == "https://platform.mureka.ai/pricing"
    assert any(item.provider_path == "n" for item in projection.field_lineage)
    assert projection.payload_bytes == second.projection.payload_bytes
    assert len(prompt) <= MUREKA_MAX_PROMPT_CHARACTERS
    assert len(prompt.encode("utf-8")) <= MUREKA_MAX_PROMPT_UTF8_BYTES
    # CJK proves the code-point and UTF-8 byte counts are materially different;
    # both local envelopes still pass before any provider request exists.
    assert len(prompt.encode("utf-8")) > len(prompt)
    assert lyric_sentinel in lyrics
    assert lyric_sentinel not in prompt
    assert len(lyrics.encode("utf-8")) > MUREKA_MAX_PROMPT_UTF8_BYTES
    assert projection.external_requests == 0
    assert projection.repository_writes == 0

    section_action_items = [
        item
        for item in projection.intent_coverage
        if item.intent_path.endswith(".sound_actions")
    ]
    assert section_action_items
    assert all(item.status == "APPROXIMATE" for item in section_action_items)
    assert all(item.budget_outcome == "compressed" for item in section_action_items)
    assert {item.intent_path for item in section_action_items}.issubset(
        set(projection.projection_loss.compressed_paths)
    )
    assert not any(
        item.intent_path == "requirements[originality-safety]"
        for item in projection.intent_coverage
    )


def test_mureka_budget_keeps_complete_semantic_units_without_head_tail_splices() -> None:
    english_source = (
        "cinematic restrained chorus with tactile piano and organic breathing dynamics; "
        "sparse piano; late dynamic lift"
    )
    english, compressed = projection_module._bounded_mureka_text(  # noqa: SLF001
        english_source,
        max_characters=40,
        max_utf8_bytes=40,
    )
    assert compressed is True
    assert english == "sparse piano;late dynamic lift"
    assert "~" not in english

    chinese_source = (
        "克制的城市夜色逐步转为明亮但不喊唱的副歌，"
        "保留呼吸留白与动态反差；尾声回到钢琴独奏"
    )
    chinese, compressed = projection_module._bounded_mureka_text(  # noqa: SLF001
        chinese_source,
        max_characters=12,
        max_utf8_bytes=36,
    )
    assert compressed is True
    assert chinese == "保留呼吸留白与动态反差"
    assert "~" not in chinese

    indivisible, compressed = projection_module._bounded_mureka_text(  # noqa: SLF001
        "contrasting-bridge-with-unstable-harmonic-turn-and-fragile-human-vocal-delivery",
        max_characters=32,
        max_utf8_bytes=32,
    )
    assert compressed is True
    assert indivisible == ""

    genre, compressed = projection_module._mureka_genre_summary(  # noqa: SLF001
        "Intimate acoustic-led songwriting with restrained textural expansion "
        "— arrangements serve the ache, not a style brand)",
        max_characters=48,
        max_utf8_bytes=48,
    )
    assert compressed is True
    assert genre == "acoustic+intimate+restrained"
    assert "not a style brand" not in genre


def test_mureka_prompt_lineage_names_only_retained_optional_source_atoms() -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    assert run.outputs.generation_package is not None
    unbreakable_summary = "超长且没有任何可安全切分标点的创作摘要" * 20
    generation_package = run.outputs.generation_package.model_copy(
        update={"prompt_zh": unbreakable_summary, "prompt_en": ""}
    )
    outputs = run.outputs.model_copy(
        update={"generation_package": generation_package}
    )
    revised_run = run.model_copy(update={"outputs": outputs})
    revised_project = project.model_copy(
        update={"runs": [revised_run], "selected_run_id": revised_run.id}
    )

    preview = compile_generation_projection(
        project=revised_project,
        run=revised_run,
        adapter="mureka_music",
        duration_ms=90_000,
        now=NOW,
    )

    prompt_lineage = next(
        item
        for item in preview.projection.field_lineage
        if item.provider_path == "prompt"
    )
    assert "Goal:" in preview.projection.payload["prompt"]
    assert "intent.creative_summary_zh" not in prompt_lineage.source_paths
    assert "requirements[intent-fact]" in prompt_lineage.source_paths
    assert "intent.identity.genre" in prompt_lineage.source_paths
    assert "intent.sections[*].sound_actions" in prompt_lineage.source_paths

    lyrics_lineage = next(
        item
        for item in preview.projection.field_lineage
        if item.provider_path == "lyrics"
    )
    assert lyrics_lineage.source_paths == ("intent.lyrics.sections",)


@pytest.mark.parametrize("adapter", ["eleven_music", "minimax_music"])
def test_undecided_vocals_fail_closed_before_provider_projection(adapter: str) -> None:
    request = CreateProjectRequest(
        title="Open Study",
        inspiration="从一句开放描述开始，不预设是否需要人声",
        creation_mode="undecided",
        intent="自由音乐创作",
        target_duration_seconds=60,
        vocals="undecided",
    )
    project, run = _frozen_project_and_run(request)

    with pytest.raises(GenerationPreflightError) as caught:
        compile_generation_projection(
            project=project,
            run=run,
            adapter=adapter,  # type: ignore[arg-type]
            duration_ms=60_000,
            max_cost_usd="0.20" if adapter == "eleven_music" else None,
            now=NOW,
        )

    assert caught.value.code == "VOCAL_DECISION_REQUIRED"


@pytest.mark.parametrize("adapter", ["eleven_music", "minimax_music"])
def test_required_vocals_without_song_plan_fail_closed(adapter: str) -> None:
    project, run = _frozen_project_and_run(_vocal_request())
    broken_outputs = run.outputs.model_copy(update={"song_plan": None})
    broken_run = run.model_copy(update={"outputs": broken_outputs})
    broken_project = project.model_copy(update={"runs": [broken_run]})

    with pytest.raises(GenerationPreflightError) as caught:
        compile_generation_projection(
            project=broken_project,
            run=broken_run,
            adapter=adapter,  # type: ignore[arg-type]
            duration_ms=90_000,
            max_cost_usd="0.30" if adapter == "eleven_music" else None,
            now=NOW,
        )

    assert caught.value.code == "SONG_PLAN_REQUIRED"


def test_provider_specific_billing_and_duration_parameters_fail_closed() -> None:
    project, run = _frozen_project_and_run(_instrumental_request())

    with pytest.raises(GenerationPreflightError) as missing_cap:
        compile_generation_projection(
            project=project,
            run=run,
            adapter="eleven_music",
            duration_ms=60_000,
            now=NOW,
        )
    assert missing_cap.value.code == "COST_CAP_REQUIRED"

    with pytest.raises(GenerationPreflightError) as crossed_cap:
        compile_generation_projection(
            project=project,
            run=run,
            adapter="minimax_music",
            duration_ms=60_000,
            max_cost_usd="0.20",
            now=NOW,
        )
    assert crossed_cap.value.code == "MINIMAX_USD_CAP_UNSUPPORTED"

    with pytest.raises(GenerationPreflightError) as preview_duration:
        compile_generation_projection(
            project=project,
            run=run,
            adapter="minimax_music",
            duration_ms=30_000,
            duration_mode="validation_preview",
            now=NOW,
        )
    assert preview_duration.value.code == "MINIMAX_PREVIEW_DURATION_UNSUPPORTED"
