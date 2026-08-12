from __future__ import annotations

import stat
from datetime import datetime, timezone
from types import SimpleNamespace

from app.backend.music_director.personal_brain import (
    PersonalTasteControlStore,
    TasteSignalControl,
    build_personal_taste_profile,
    work_order_context_from_profile,
)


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
