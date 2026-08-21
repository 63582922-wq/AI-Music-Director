from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeProject,
    GenerationTake,
    LyricSection,
    LyricTranslationArtifact,
    LyricTranslationLine,
    ReleasePackageRequest,
    SongPlan,
    SunoLyricsFidelityReport,
    SunoTimestampedLyricSegment,
)
from app.backend.music_director.lyrics_translation import (
    lyric_source_records,
    lyrics_source_sha256,
    song_plan_sha256,
)
from app.backend.music_director.release_package import build_release_package


NOW = datetime(2026, 8, 15, 12, 0, tzinfo=timezone.utc)
SUBMITTED_LYRICS = "[Verse]\n提交第一句\n提交第二句"


def _fixture(
    report: SunoLyricsFidelityReport | None,
) -> tuple[CreativeProject, GenerationTake, object, bytes, ReleasePackageRequest]:
    source = CreateProjectRequest(
        title="歌词证据边界",
        inspiration="把方案歌词与实际演唱歌词分开保存",
        creation_mode="vocal_song",
        intent="中文人声作品",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="方案里的一句，不应冒充平台提交文本",
        lyrics_fidelity="preserve_exact",
        target_duration_seconds=30,
    )
    run = HeuristicMusicEngine().direct(
        "project-release-lyrics",
        source,
        run_id="run-release-lyrics",
        source_revision=1,
    )
    project = CreativeProject(
        id="project-release-lyrics",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=source,
        runs=[run],
        selected_run_id=run.id,
    )
    audio_content = b"registered-suno-audio-for-release-package-test"
    take = GenerationTake(
        id="take-release-lyrics",
        project_id=project.id,
        run_id=run.id,
        filename="suno-version-a.mp3",
        relative_path="project-release-lyrics/suno-version-a.mp3",
        sha256=hashlib.sha256(audio_content).hexdigest(),
        mime_type="audio/mpeg",
        size_bytes=len(audio_content),
        duration_seconds=30,
        provider="SunoAPI.org",
        provider_job_id="audio-release-lyrics",
        origin="generated_api",
        generation_job_id="job-release-lyrics",
        adapter="sunoapi_org",
        model_id="V5",
        output_format="provider_original",
        request_sha256="a" * 64,
        lyrics_fidelity=report,
        imported_at=NOW,
    )
    job = SimpleNamespace(
        take_id=take.id,
        take_ids=[take.id],
        adapter="sunoapi_org",
        vocal_status="required",
        request_payload={"prompt": SUBMITTED_LYRICS},
        request_sha256="a" * 64,
        payload_sha256="b" * 64,
        authorized_at=NOW,
        submitted_at=NOW,
        completed_at=NOW,
    )
    request = ReleasePackageRequest(
        expected_take_sha256=take.sha256,
        release_title="歌词证据边界",
        rights_holder="测试权利人",
        composer="测试作曲者",
        lyricist="测试作词者",
        performer="测试演唱者",
        intended_platforms=["netease_cloud_music"],
        commercial_rights_attested=True,
        source_rights_attested=True,
    )
    return project, take, job, audio_content, request


def _report(status: str) -> SunoLyricsFidelityReport:
    if status == "UNAVAILABLE":
        return SunoLyricsFidelityReport(
            status="UNAVAILABLE",
            provider_task_id="task-release-lyrics",
            provider_audio_id="audio-release-lyrics",
            requested_lyrics_sha256=hashlib.sha256(
                SUBMITTED_LYRICS.encode("utf-8")
            ).hexdigest(),
            requested_line_count=2,
            actual_segment_count=0,
            ordered_match_count=0,
            ordered_coverage_ratio=0,
            missing_occurrence_count=2,
            extra_occurrence_count=0,
            reordered_occurrence_count=0,
            issues=["timestamped_lyrics_unavailable"],
            checked_at=NOW,
            evidence_boundary="平台时间戳歌词不可用，不能判断实际演唱歌词。",
        )
    return SunoLyricsFidelityReport(
        status="DEVIATED",
        provider_task_id="task-release-lyrics",
        provider_audio_id="audio-release-lyrics",
        requested_lyrics_sha256=hashlib.sha256(
            SUBMITTED_LYRICS.encode("utf-8")
        ).hexdigest(),
        provider_prompt_sha256=hashlib.sha256(
            SUBMITTED_LYRICS.encode("utf-8")
        ).hexdigest(),
        provider_prompt_matches_request=True,
        requested_line_count=2,
        actual_segment_count=2,
        ordered_match_count=1,
        ordered_coverage_ratio=0.5,
        missing_occurrence_count=1,
        extra_occurrence_count=1,
        reordered_occurrence_count=0,
        actual_segments=[
            SunoTimestampedLyricSegment(
                text="提交第一句",
                start_seconds=1.2,
                end_seconds=3.4,
                alignment_succeeded=True,
            ),
            SunoTimestampedLyricSegment(
                text="平台额外唱了一句",
                start_seconds=3.5,
                end_seconds=5.8,
                alignment_succeeded=True,
            ),
        ],
        issues=["missing_approved_lyric_occurrences", "unexpected_sung_content"],
        checked_at=NOW,
        evidence_boundary="平台时间戳歌词与冻结提交文本的确定性比较。",
    )


def test_release_package_keeps_reading_translation_separate_from_submitted_lyrics() -> None:
    project, take, job, audio_content, request = _fixture(None)
    run = project.runs[0]
    song_plan = SongPlan(
        working_title="Long After You",
        language="English",
        lyrics_origin="agent_original",
        perspective="first person",
        core_hook="Long after you let go",
        structure=["Verse", "Chorus"],
        sections=[
            LyricSection(
                name="Verse",
                role="verse",
                section_type="vocal",
                purpose="ordinary absence",
                lyrics=["Morning light on the empty chair"],
                vocal_delivery="close",
            ),
            LyricSection(
                name="Chorus",
                role="chorus",
                section_type="vocal",
                purpose="hook",
                lyrics=["Long after you let go"],
                vocal_delivery="open",
            ),
        ],
        melodic_strategy="narrow verse, open hook",
        lyrical_arc="habit becomes recognition",
        writing_notes=["stay concrete"],
        avoid=["generic forever language"],
    )
    run.outputs.song_plan = song_plan
    records = lyric_source_records(song_plan)
    translations = ["晨光落在那把空椅子上", "在你放手很久以后"]
    artifact = LyricTranslationArtifact(
        id="translation-release-test",
        project_id=project.id,
        run_id=run.id,
        song_plan_sha256=song_plan_sha256(song_plan),
        lyrics_source_sha256=lyrics_source_sha256(records),
        lines=[
            LyricTranslationLine(
                **record,
                translated_text=translated,
            )
            for record, translated in zip(records, translations, strict=True)
        ],
        provider="minimax_m3",
        model="MiniMax-M3",
        request_sha256="c" * 64,
        response_sha256="d" * 64,
        created_at=NOW,
        evidence_boundary="阅读翻译，没有提交给音乐模型。",
    )
    project.lyric_translations.append(artifact)

    package = build_release_package(
        project=project,
        take=take,
        job=job,
        audio_content=audio_content,
        request=request,
        generated_at=NOW,
    )

    with zipfile.ZipFile(BytesIO(package.content)) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("发行证据/manifest.json"))
        translation = archive.read(
            "歌词/英文歌词中文对照（仅供阅读）.txt"
        ).decode("utf-8")
        submitted = archive.read("歌词/提交给生成模型的歌词.txt").decode("utf-8")

    assert manifest["format"] == "ai-music-director-release-preparation-v3"
    assert manifest["lyrics"]["display_translation"]["provider_visibility"] == "NEVER"
    assert "歌词/英文歌词中文对照（仅供阅读）.txt" in names
    assert "Morning light on the empty chair\n晨光落在那把空椅子上" in translation
    assert "晨光落在那把空椅子上" not in submitted


def test_release_package_separates_submitted_and_deviated_timestamped_lyrics() -> None:
    project, take, job, audio, request = _fixture(_report("DEVIATED"))

    artifact = build_release_package(
        project=project,
        take=take,
        job=job,  # type: ignore[arg-type]
        audio_content=audio,
        request=request,
        generated_at=NOW,
    )

    with zipfile.ZipFile(BytesIO(artifact.content)) as package:
        names = set(package.namelist())
        submitted = package.read("歌词/提交给生成模型的歌词.txt").decode("utf-8")
        actual = package.read("歌词/实际演唱歌词（平台时间戳证据）.txt").decode(
            "utf-8"
        )
        manifest = json.loads(package.read("发行证据/manifest.json"))

    assert "歌词/歌词.txt" not in names
    assert SUBMITTED_LYRICS.strip() in submitted
    assert "方案里的一句" not in submitted
    assert "不证明模型逐字演唱" in submitted
    assert "[00001.200–00003.400] 提交第一句" in actual
    assert "[00003.500–00005.800] 平台额外唱了一句" in actual
    assert manifest["format"] == "ai-music-director-release-preparation-v3"
    assert manifest["verification"]["physical_file"]["status"] == "VERIFIED"
    assert manifest["verification"]["lyrics_fidelity"]["status"] == "DEVIATED"
    assert manifest["lyrics"]["submitted"]["source"] == (
        "frozen_suno_generation_request"
    )
    assert manifest["lyrics"]["actual_timestamped"]["included"] is True


@pytest.mark.parametrize(
    ("report", "expected_status"),
    [(None, "NOT_CHECKED"), (_report("UNAVAILABLE"), "UNAVAILABLE")],
)
def test_release_package_never_claims_actual_lyrics_without_timestamped_evidence(
    report: SunoLyricsFidelityReport | None,
    expected_status: str,
) -> None:
    project, take, job, audio, request = _fixture(report)

    artifact = build_release_package(
        project=project,
        take=take,
        job=job,  # type: ignore[arg-type]
        audio_content=audio,
        request=request,
        generated_at=NOW,
    )

    with zipfile.ZipFile(BytesIO(artifact.content)) as package:
        names = set(package.namelist())
        manifest = json.loads(package.read("发行证据/manifest.json"))

    assert "歌词/提交给生成模型的歌词.txt" in names
    assert "歌词/实际演唱歌词（平台时间戳证据）.txt" not in names
    assert manifest["verification"]["physical_file"]["status"] == "VERIFIED"
    assert manifest["verification"]["lyrics_fidelity"]["status"] == expected_status
    assert manifest["lyrics"]["actual_timestamped"]["included"] is False


def test_release_package_surfaces_a_fidelity_report_bound_to_other_submitted_text() -> None:
    mismatched_report = _report("DEVIATED").model_copy(
        update={"requested_lyrics_sha256": "f" * 64}
    )
    project, take, job, audio, request = _fixture(mismatched_report)

    artifact = build_release_package(
        project=project,
        take=take,
        job=job,  # type: ignore[arg-type]
        audio_content=audio,
        request=request,
        generated_at=NOW,
    )

    with zipfile.ZipFile(BytesIO(artifact.content)) as package:
        manifest = json.loads(package.read("发行证据/manifest.json"))

    fidelity = manifest["verification"]["lyrics_fidelity"]
    assert fidelity["status"] == "EVIDENCE_MISMATCH"
    assert fidelity["reported_status"] == "DEVIATED"
    assert "不得据此声明" in fidelity["statement"]
