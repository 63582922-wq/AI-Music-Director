from __future__ import annotations

import ast
import stat
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from app.backend.music_director.personal_brain import (
    PersonalTasteControlStore,
    TasteSignalControl,
    build_personal_taste_profile,
    work_order_context_from_profile,
)
from app.backend.music_director.models import CreateProjectRequest


NOW = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)


def _project(
    project_id: str,
    title: str,
    reason: str,
    *,
    score: int = 3,
    origin: str = "generated_api",
    adapter: str = "mureka_music",
) -> SimpleNamespace:
    evaluation = SimpleNamespace(
        reason=reason,
        score=score,
        favorite=False,
        created_at=NOW,
    )
    take = SimpleNamespace(
        id=f"take-{project_id}",
        generation_job_id=None,
        origin=origin,
        adapter=adapter,
        evaluation=evaluation,
    )
    return SimpleNamespace(
        id=project_id,
        source=SimpleNamespace(title=title),
        generation_jobs=[],
        takes=[take],
        take_comparisons=[],
        generation_batches=[],
    )


def test_cross_project_signal_activates_but_single_project_observations_do_not() -> None:
    profile = build_personal_taste_profile(
        [
            _project("one", "作品一", "太平了，情绪不够"),
            _project("two", "作品二", "完全没有起伏"),
            _project(
                "three",
                "作品三",
                "最打动的是副歌，有记忆点，其次是钢琴的旋律，但还是太平",
            ),
        ],
        generated_at=NOW,
    )

    signals = {signal.id: signal for signal in profile.signals}
    assert profile.active_signal_count == 1
    assert signals["dynamic-contrast-v1"].status == "ACTIVE"
    assert signals["dynamic-contrast-v1"].confidence == "MEDIUM"
    assert signals["dynamic-contrast-v1"].project_count == 3
    assert signals["memorable-chorus-v1"].status == "EVIDENCE_ONLY"
    assert signals["piano-melody-v1"].status == "EVIDENCE_ONLY"


def test_internal_and_explicit_technical_evidence_is_excluded() -> None:
    profile = build_personal_taste_profile(
        [
            _project("fixture", "E2E 文件验收", "完全没有起伏"),
            _project("technical", "正常标题", "只验证文件闭环，不把测试件解释为审美偏好"),
            _project("manual", "手动导入", "太平", origin="manual_import"),
            _project("real", "真实作品", "太平了"),
        ],
        generated_at=NOW,
    )

    assert profile.eligible_project_count == 1
    assert profile.eligible_evidence_count == 1
    assert profile.excluded_evidence_count == 3
    assert profile.signals[0].status == "EVIDENCE_ONLY"


def test_control_store_mutes_and_reenables_without_changing_source_evidence(tmp_path) -> None:
    store = PersonalTasteControlStore(tmp_path / "brain" / "controls.json")
    store.set("dynamic-contrast-v1", enabled=False, reason="这首歌需要保持平静")
    controls = store.load()

    assert controls["dynamic-contrast-v1"].enabled is False
    assert controls["dynamic-contrast-v1"].reason == "这首歌需要保持平静"
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert "api_key" not in store.path.read_text(encoding="utf-8").casefold()

    projects = [
        _project("one", "作品一", "太平"),
        _project("two", "作品二", "没有起伏"),
    ]
    muted = build_personal_taste_profile(projects, controls=controls, generated_at=NOW)
    assert muted.signals[0].status == "MUTED"
    assert muted.active_signal_count == 0

    store.set("dynamic-contrast-v1", enabled=True, reason="确认这是我的偏好")
    enabled = build_personal_taste_profile(
        projects,
        controls=store.load(),
        generated_at=NOW,
    )
    assert enabled.signals[0].status == "ACTIVE"
    assert enabled.signals[0].confidence == "USER_CONFIRMED"


def test_explicit_confirmation_can_promote_one_project_observation() -> None:
    controls = {
        "memorable-chorus-v1": TasteSignalControl(
            enabled=True,
            reason="我确认副歌记忆点是长期偏好",
            updated_at=NOW,
        )
    }
    profile = build_personal_taste_profile(
        [_project("one", "作品一", "最打动的是副歌，有记忆点")],
        controls=controls,
        generated_at=NOW,
    )

    signal = next(item for item in profile.signals if item.id == "memorable-chorus-v1")
    assert signal.status == "ACTIVE"
    assert signal.confidence == "USER_CONFIRMED"
    assert signal.applied_to_new_runs is True


def test_work_order_context_uses_only_active_signals_and_keeps_exact_lineage() -> None:
    profile = build_personal_taste_profile(
        [
            _project("one", "作品一", "太平"),
            _project("two", "作品二", "没有起伏"),
            _project("three", "作品三", "副歌有记忆点，但情绪不够"),
        ],
        generated_at=NOW,
    )

    preferences, evidence = work_order_context_from_profile(
        profile,
        preference_capacity=24,
        evidence_capacity=20,
    )

    assert [item.id for item in preferences] == ["personal-brain-dynamic-contrast-v1"]
    assert preferences[0].challengeable is True
    assert len(evidence) == 1
    assert "take-evaluation:take-one" in evidence[0].provenance
    assert "跨 3 个项目的暂定聚合" in evidence[0].boundary
    assert "不得覆盖当前项目明确要求" in evidence[0].boundary


def _confirmed_piano_and_hook_profile():
    controls = {
        signal_id: TasteSignalControl(
            enabled=True,
            reason="用户确认可用于新作品",
            updated_at=NOW,
        )
        for signal_id in ("piano-melody-v1", "memorable-chorus-v1")
    }
    return build_personal_taste_profile(
        [
            _project(
                "one",
                "作品一",
                "最打动的是副歌，有记忆点，钢琴的旋律也很喜欢",
            )
        ],
        controls=controls,
        generated_at=NOW,
    )


def _context_ids(profile, request: CreateProjectRequest) -> list[str]:
    preferences, _ = work_order_context_from_profile(
        profile,
        preference_capacity=24,
        evidence_capacity=20,
        request=request,
    )
    return [item.id for item in preferences]


def test_project_relevance_gate_does_not_add_piano_or_hook_to_plain_rock() -> None:
    profile = _confirmed_piano_and_hook_profile()
    request = CreateProjectRequest(
        title="新作品",
        inspiration="做一首向前推进的热血作品",
        creation_mode="vocal_song",
        style_tags=["乐队摇滚"],
        vocals="vocal",
    )

    assert _context_ids(profile, request) == []


def test_project_relevance_gate_does_not_treat_lyric_words_as_arrangement_requests() -> None:
    profile = _confirmed_piano_and_hook_profile()
    request = CreateProjectRequest(
        title="新作品",
        inspiration="做一首向前推进的热血摇滚",
        creation_mode="vocal_song",
        vocals="vocal",
        lyrics_seed="[Chorus]\n那架旧钢琴还在我梦里",
    )

    assert _context_ids(profile, request) == []


def test_project_relevance_gate_adds_only_explicitly_requested_piano_or_hook() -> None:
    profile = _confirmed_piano_and_hook_profile()
    piano_request = CreateProjectRequest(
        title="钢琴叙事",
        inspiration="让 Rhodes 成为主要情感键盘",
        creation_mode="vocal_song",
        vocals="vocal",
    )
    hook_request = CreateProjectRequest(
        title="抓耳副歌",
        inspiration="需要一个能记住的 Hook",
        creation_mode="vocal_song",
        vocals="vocal",
    )

    assert _context_ids(profile, piano_request) == ["personal-brain-piano-melody-v1"]
    assert _context_ids(profile, hook_request) == ["personal-brain-memorable-chorus-v1"]


def test_dynamic_statement_does_not_prescribe_song_form() -> None:
    profile = build_personal_taste_profile(
        [
            _project("one", "作品一", "太平"),
            _project("two", "作品二", "没有起伏"),
        ],
        generated_at=NOW,
    )
    request = CreateProjectRequest(title="自由结构", inspiration="不预设曲式")

    preferences, _ = work_order_context_from_profile(
        profile,
        preference_capacity=24,
        evidence_capacity=20,
        request=request,
    )

    assert [item.id for item in preferences] == ["personal-brain-dynamic-contrast-v1"]
    assert "副歌" not in preferences[0].statement
    assert "桥段" not in preferences[0].statement
    assert "统一曲式" not in preferences[0].statement


def test_vocal_naturalness_is_not_added_to_pure_instrumental_request() -> None:
    controls = {
        "vocal-naturalness-v1": TasteSignalControl(
            enabled=True,
            reason="用户确认人声自然度是长期偏好",
            updated_at=NOW,
        )
    }
    profile = build_personal_taste_profile(
        [_project("one", "作品一", "人声不自然")],
        controls=controls,
        generated_at=NOW,
    )
    instrumental = CreateProjectRequest(
        title="纯器乐",
        creation_mode="instrumental_music",
        vocals="instrumental",
    )
    vocal = CreateProjectRequest(
        title="人声歌曲",
        creation_mode="vocal_song",
        vocals="vocal",
    )

    assert _context_ids(profile, instrumental) == []
    assert _context_ids(profile, vocal) == ["personal-brain-vocal-naturalness-v1"]


def test_all_service_personalization_call_sites_pass_the_source_request() -> None:
    service_path = (
        Path(__file__).parents[1] / "app" / "backend" / "music_director" / "service.py"
    )
    tree = ast.parse(service_path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_personalize_work_order"
    ]

    assert len(calls) == 4
    assert all(len(call.args) == 2 for call in calls)
