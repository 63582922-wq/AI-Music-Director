"""Truthful, local-only release-preparation packages for verified Takes.

This module intentionally produces an evidence package, not a copyright
certificate, mastering pass, distribution submission, or commercial-clearance
opinion.  The audio bytes included in a package are always the registered
original file; no transcoding is performed.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import (
    CreativeProject,
    GenerationJob,
    GenerationTake,
    LyricTranslationArtifact,
    ReleasePackageRequest,
    SunoLyricsFidelityReport,
)
from .lyrics_translation import (
    lyric_source_records,
    lyrics_source_sha256,
    song_plan_sha256,
)


class ReleasePackageError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ReleasePackageArtifact:
    filename: str
    content: bytes


def build_release_package(
    *,
    project: CreativeProject,
    take: GenerationTake,
    job: GenerationJob | None,
    audio_content: bytes,
    request: ReleasePackageRequest,
    generated_at: datetime | None = None,
) -> ReleasePackageArtifact:
    """Create a compact ZIP without changing the registered source audio."""

    if hashlib.sha256(audio_content).hexdigest() != take.sha256:
        raise ReleasePackageError("registered audio checksum no longer matches its record")
    if len(audio_content) != take.size_bytes:
        raise ReleasePackageError("registered audio size no longer matches its record")

    generated = generated_at or datetime.now(timezone.utc)
    run = next((item for item in project.runs if item.id == take.run_id), None)
    if run is None:
        raise ReleasePackageError("this audio has no recoverable plan lineage")
    if take.origin == "generated_api" and job is None:
        raise ReleasePackageError("generated audio has no recoverable provider job lineage")
    if job is not None and take.id not in {job.take_id, *job.take_ids}:
        raise ReleasePackageError("audio is not bound to its recorded provider job")

    title = request.release_title.strip() or _title_from_run_or_project(project, run.outputs.song_plan)
    plan_lyrics = _render_lyrics(run.outputs.song_plan)
    submitted_lyrics, submitted_lyrics_source = _submitted_lyrics(
        plan_lyrics=plan_lyrics,
        take=take,
        job=job,
    )
    submitted_lyrics_artifact = (
        "歌词/提交给生成模型的歌词.txt" if submitted_lyrics else None
    )
    submitted_lyrics_sha256 = (
        hashlib.sha256(submitted_lyrics.encode("utf-8")).hexdigest()
        if submitted_lyrics
        else None
    )
    actual_lyrics_artifact = (
        "歌词/实际演唱歌词（平台时间戳证据）.txt"
        if _has_timestamped_lyrics(take.lyrics_fidelity)
        else None
    )
    display_translation = _valid_display_translation(project, run)
    display_translation_artifact = (
        "歌词/英文歌词中文对照（仅供阅读）.txt"
        if display_translation is not None
        else None
    )
    audio_spec = _audio_spec(take)
    manifest = {
        "format": "ai-music-director-release-preparation-v3",
        "generated_at": generated.isoformat(),
        "boundary": (
            "This is a creator-supplied evidence package, not a copyright registration, "
            "commercial-clearance opinion, mastering certificate, or platform approval."
        ),
        "release": {
            "title": title,
            "rights_holder": request.rights_holder,
            "lyricist": request.lyricist,
            "composer": request.composer,
            "performer": request.performer,
            "intended_platforms": request.intended_platforms,
        },
        "creator_attestations": {
            "commercial_rights_attested": request.commercial_rights_attested,
            "source_rights_attested": request.source_rights_attested,
            "statement": (
                "The creator attests that they hold the rights needed for the submitted "
                "materials and intended release. This attestation has not been independently verified."
            ),
        },
        "audio_original": audio_spec,
        "verification": {
            "physical_file": {
                "status": "VERIFIED",
                "basis": ["sha256", "size_bytes"],
                "statement": (
                    "打包时已重新核对本地音频的 SHA-256 与字节数；这只证明登记文件未被替换，"
                    "不证明歌词忠实度、音乐质量、母带质量或平台过审。"
                ),
            },
            "lyrics_fidelity": _lyrics_fidelity_manifest(
                take=take,
                submitted_lyrics_sha256=submitted_lyrics_sha256,
                actual_lyrics_artifact=actual_lyrics_artifact,
            ),
        },
        "audio_delivery_assessment": _delivery_assessment(take),
        "creative_lineage": {
            "project_id": project.id,
            "project_revision": project.revision,
            "run_id": run.id,
            "run_source_revision": run.source_revision,
            "creative_contract_sha256": run.creative_contract_sha256,
            "take_id": take.id,
            "take_origin": take.origin,
            "provider": take.provider,
            "adapter": take.adapter,
            "model_id": take.model_id,
            "generation_job_id": take.generation_job_id,
            "provider_output_or_choice_id": take.provider_job_id,
            "request_sha256": take.request_sha256,
            "generation_request_sha256": job.request_sha256 if job else None,
            "generation_payload_sha256": job.payload_sha256 if job else None,
            "authorized_at": job.authorized_at.isoformat() if job and job.authorized_at else None,
            "submitted_at": job.submitted_at.isoformat() if job and job.submitted_at else None,
            "completed_at": job.completed_at.isoformat() if job and job.completed_at else None,
        },
        "source_evidence": [
            {
                "asset_id": asset.id,
                "filename": asset.filename,
                "kind": asset.kind,
                "creative_use": asset.creative_use,
                "fidelity": asset.fidelity,
                "sha256": asset.sha256,
                "rights_basis": asset.audio_rights_basis,
                "analysis_status": asset.analysis_status,
            }
            for asset in (run.source_asset_snapshot or project.source_assets)
        ],
        "lyrics": {
            "submitted": {
                "included": bool(submitted_lyrics),
                "artifact": submitted_lyrics_artifact,
                "source": submitted_lyrics_source,
                "plan_origin": (
                    run.outputs.song_plan.lyrics_origin
                    if run.outputs.song_plan
                    else None
                ),
                "sha256": submitted_lyrics_sha256,
                "statement": (
                    "这是冻结的生成请求或创作方案文本，不等于模型实际演唱的歌词。"
                ),
            },
            "actual_timestamped": {
                "included": actual_lyrics_artifact is not None,
                "artifact": actual_lyrics_artifact,
                "statement": (
                    "只有取得并保存平台时间戳歌词证据时才包含此文件；"
                    "没有该文件不能推断音频按提交歌词演唱。"
                ),
            },
            "display_translation": {
                "included": display_translation_artifact is not None,
                "artifact": display_translation_artifact,
                "source_lyrics_sha256": (
                    display_translation.lyrics_source_sha256
                    if display_translation is not None
                    else None
                ),
                "provider_visibility": "NEVER",
                "statement": (
                    "这是基于英文创作方案生成的中文阅读翻译；它没有提交给音乐模型，"
                    "也不证明音频实际逐字演唱了英文原词。"
                    if display_translation is not None
                    else "本包没有当前歌词版本的中文阅读翻译。"
                ),
            },
        },
        "next_steps": [
            "Verify the provider's current commercial-use terms and the distributor/platform requirements on the day of submission.",
            "Keep this ZIP and the original audio unchanged as an evidence snapshot.",
            "If a distributor requires a lossless master, use a genuine provider lossless export or a qualified mastering workflow; do not convert this MP3 to WAV and call it higher quality.",
            "Complete cover art, credits, territory, release date, ISRC/UPC and distributor-specific declarations outside this package.",
        ],
    }
    package_name = f"{_safe_stem(title)}-发行准备包.zip"
    audio_name = f"原始音频/{Path(take.filename).name}"
    with io.BytesIO() as buffer:
        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr(audio_name, audio_content)
            archive.writestr("发行证据/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            archive.writestr("发行证据/音频规格.txt", _render_audio_spec(audio_spec, take))
            archive.writestr("发行证据/发行前核对.txt", _checklist_text(take))
            if submitted_lyrics and submitted_lyrics_artifact:
                archive.writestr(
                    submitted_lyrics_artifact,
                    _render_submitted_lyrics(
                        submitted_lyrics,
                        source=submitted_lyrics_source,
                    ),
                )
            if actual_lyrics_artifact and take.lyrics_fidelity is not None:
                archive.writestr(
                    actual_lyrics_artifact,
                    _render_actual_timestamped_lyrics(take.lyrics_fidelity),
                )
            if display_translation_artifact and display_translation is not None:
                archive.writestr(
                    display_translation_artifact,
                    _render_display_translation(display_translation),
                )
        content = buffer.getvalue()
    return ReleasePackageArtifact(filename=package_name, content=content)


def _audio_spec(take: GenerationTake) -> dict[str, Any]:
    return {
        "original_filename": take.filename,
        "sha256": take.sha256,
        "size_bytes": take.size_bytes,
        "codec": take.codec,
        "mime_type": take.mime_type,
        "duration_seconds": take.duration_seconds,
        "sample_rate_hz": take.sample_rate_hz,
        "channels": take.channels,
        "bitrate_bps": take.bitrate_bps,
        "output_format": take.output_format,
        "original_bytes_preserved": True,
    }


def _delivery_assessment(take: GenerationTake) -> dict[str, Any]:
    advisory: list[str] = []
    codec = (take.codec or "").upper()
    if codec not in {"WAV", "FLAC", "PCM"}:
        advisory.append("当前原件是有损压缩音频；保留原件，若发行商要求无损母带，请取得真正无损源或进行人工母带处理。")
    if take.sample_rate_hz is None:
        advisory.append("未记录采样率；提交前请在发行商后台核对实际文件规格。")
    elif take.sample_rate_hz < 44_100:
        advisory.append("采样率低于 44.1 kHz；不建议直接作为常规音乐发行母带提交。")
    if take.bitrate_bps is None and codec == "MP3":
        advisory.append("未记录 MP3 码率；不可把该文件标记为高码率母带。")
    elif codec == "MP3" and take.bitrate_bps < 192_000:
        advisory.append("MP3 码率低于 192 kbps；建议重新生成或交给工程师评估，不要只改文件扩展名。")
    if take.deterministic_audio_analysis is None:
        advisory.append("尚未完成本地物理音频分析；建议先在本工具中重新核验文件。")
    elif take.deterministic_audio_analysis.clipping_fraction > 0.001:
        advisory.append("检测到削波风险；发布前建议人工监听并考虑重新生成或母带处理。")
    if not advisory:
        advisory.append("文件规格已被记录，但音色、混音审美、响度和平台审核仍需要人工监听与发行商确认。")
    return {
        "status": "REVIEW_BEFORE_DISTRIBUTION",
        "advisories": advisory,
        "not_proven": [
            "mastering quality",
            "copyright registration",
            "commercial clearance",
            "platform acceptance",
        ],
    }


def _render_lyrics(song_plan: Any) -> str:
    if song_plan is None:
        return ""
    sections: list[str] = []
    for section in song_plan.sections:
        if section.section_type != "vocal" or not section.lyrics:
            continue
        sections.append(f"[{section.name}]\n" + "\n".join(section.lyrics))
    return "\n\n".join(sections).strip() + ("\n" if sections else "")


def _valid_display_translation(
    project: CreativeProject,
    run: Any,
) -> LyricTranslationArtifact | None:
    song_plan = run.outputs.song_plan
    if song_plan is None:
        return None
    try:
        expected_plan_sha = song_plan_sha256(song_plan)
        expected_lyrics_sha = lyrics_source_sha256(lyric_source_records(song_plan))
    except Exception:
        return None
    return next(
        (
            item
            for item in reversed(project.lyric_translations)
            if item.run_id == run.id
            and item.song_plan_sha256 == expected_plan_sha
            and item.lyrics_source_sha256 == expected_lyrics_sha
        ),
        None,
    )


def _render_display_translation(artifact: LyricTranslationArtifact) -> str:
    lines = [
        "AI Music Director｜英文歌词中文对照（仅供阅读）",
        "边界：英文是创作方案中的演唱歌词；中文没有提交给音乐模型，也不证明音频实际唱词。",
        f"英文歌词 SHA-256：{artifact.lyrics_source_sha256}",
        "",
    ]
    current_section: tuple[int, str] | None = None
    for line in artifact.lines:
        section = (line.section_index, line.section_name)
        if section != current_section:
            if current_section is not None:
                lines.append("")
            lines.append(f"[{line.section_name}]")
            current_section = section
        lines.append(line.source_text)
        lines.append(line.translated_text)
    return "\n".join(lines).rstrip() + "\n"


def _submitted_lyrics(
    *,
    plan_lyrics: str,
    take: GenerationTake,
    job: GenerationJob | None,
) -> tuple[str, str | None]:
    """Resolve submitted text without relabelling a Run plan as provider fact."""

    if (
        take.adapter == "sunoapi_org"
        and job is not None
        and job.adapter == "sunoapi_org"
        and job.vocal_status == "required"
    ):
        prompt = job.request_payload.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            return prompt, "frozen_suno_generation_request"
        return "", "suno_submission_not_recoverable"
    if plan_lyrics:
        return plan_lyrics, "frozen_run_song_plan_not_provider_submission_proof"
    return "", None


def _has_timestamped_lyrics(
    report: SunoLyricsFidelityReport | None,
) -> bool:
    return bool(
        report is not None
        and report.status in {"MATCHED", "DEVIATED"}
        and report.actual_segments
    )


def _lyrics_fidelity_manifest(
    *,
    take: GenerationTake,
    submitted_lyrics_sha256: str | None,
    actual_lyrics_artifact: str | None,
) -> dict[str, Any]:
    report = take.lyrics_fidelity
    if submitted_lyrics_sha256 is None:
        return {
            "status": "NOT_APPLICABLE",
            "actual_lyrics_artifact": None,
            "statement": "本次发布包没有可恢复的提交歌词，因此不作歌词忠实度声明。",
        }
    if report is None:
        return {
            "status": "NOT_CHECKED",
            "actual_lyrics_artifact": None,
            "statement": (
                "音频文件已核验，但歌词尚未取得平台时间戳证据；"
                "不得把提交歌词视为实际演唱歌词。"
            ),
        }

    result: dict[str, Any] = {
        "status": report.status,
        "provider": report.provider,
        "provider_task_id": report.provider_task_id,
        "provider_audio_id": report.provider_audio_id,
        "requested_lyrics_sha256": report.requested_lyrics_sha256,
        "provider_prompt_sha256": report.provider_prompt_sha256,
        "provider_prompt_matches_request": report.provider_prompt_matches_request,
        "requested_line_count": report.requested_line_count,
        "actual_segment_count": report.actual_segment_count,
        "ordered_match_count": report.ordered_match_count,
        "ordered_coverage_ratio": report.ordered_coverage_ratio,
        "missing_occurrence_count": report.missing_occurrence_count,
        "extra_occurrence_count": report.extra_occurrence_count,
        "reordered_occurrence_count": report.reordered_occurrence_count,
        "provider_alignment_value": report.provider_alignment_value,
        "provider_response_sha256": report.provider_response_sha256,
        "issues": report.issues,
        "checked_at": report.checked_at.isoformat(),
        "actual_lyrics_artifact": actual_lyrics_artifact,
        "evidence_boundary": report.evidence_boundary,
        "statement": (
            "歌词状态来自平台时间戳歌词与冻结提交文本的确定性对比，"
            "独立于物理音频文件校验；它不证明发音、音高、情绪或音乐审美。"
        ),
    }
    if report.requested_lyrics_sha256 != submitted_lyrics_sha256:
        result.update(
            {
                "status": "EVIDENCE_MISMATCH",
                "reported_status": report.status,
                "statement": (
                    "歌词核验报告绑定的提交文本与本包恢复的冻结提交歌词不一致；"
                    "保留证据供排查，但不得据此声明歌词一致或偏离程度。"
                ),
            }
        )
    return result


def _render_submitted_lyrics(lyrics: str, *, source: str | None) -> str:
    source_label = {
        "frozen_suno_generation_request": "冻结的 Suno 生成请求",
        "frozen_run_song_plan_not_provider_submission_proof": "冻结的创作方案（不是平台提交证明）",
        "suno_submission_not_recoverable": "Suno 提交文本不可恢复",
    }.get(source, "来源未记录")
    return (
        "AI Music Director｜提交给生成模型的歌词\n"
        f"来源：{source_label}\n"
        "边界：这份文本记录提交或方案内容，不证明模型逐字演唱。\n\n"
        f"{lyrics.strip()}\n"
    )


def _render_actual_timestamped_lyrics(report: SunoLyricsFidelityReport) -> str:
    status_label = "一致" if report.status == "MATCHED" else "存在偏离"
    lines = [
        "AI Music Director｜实际演唱歌词（平台时间戳证据）",
        f"核验状态：{status_label}",
        f"平台任务：{report.provider_task_id}",
        f"平台音频：{report.provider_audio_id}",
        (
            "边界：以下内容来自 Suno 时间戳歌词接口，不是独立语音转写；"
            "它可用于识别遗漏、重复和顺序偏离，不能证明发音、音高、情绪或音乐质量。"
        ),
        "",
    ]
    lines.extend(
        (
            f"[{segment.start_seconds:09.3f}–{segment.end_seconds:09.3f}] "
            f"{segment.text}"
        )
        for segment in report.actual_segments
    )
    return "\n".join(lines) + "\n"


def _title_from_run_or_project(project: CreativeProject, song_plan: Any) -> str:
    for candidate in (
        getattr(song_plan, "working_title", None),
        project.source.title,
        "未命名作品",
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return "未命名作品"


def _safe_stem(value: str) -> str:
    stem = re.sub(r'[\\/:*?"<>|\r\n]+', "-", value).strip(" .-")
    return (stem or "未命名作品")[:80]


def _render_audio_spec(spec: dict[str, Any], take: GenerationTake) -> str:
    bitrate = f"{spec['bitrate_bps'] / 1000:g} kbps" if spec["bitrate_bps"] else "未记录"
    sample_rate = f"{spec['sample_rate_hz'] / 1000:g} kHz" if spec["sample_rate_hz"] else "未记录"
    return "\n".join(
        [
            "AI Music Director｜原始音频规格",
            f"文件：{spec['original_filename']}",
            f"SHA-256：{spec['sha256']}",
            f"编码：{spec['codec'] or '未记录'}",
            f"采样率：{sample_rate}",
            f"码率：{bitrate}",
            f"声道：{spec['channels'] or '未记录'}",
            f"时长：{spec['duration_seconds'] or '未记录'} 秒",
            "原始字节已保留；本包未转码、未升采样、未进行母带处理。",
        ]
    ) + "\n"


def _checklist_text(take: GenerationTake) -> str:
    return "\n".join(
        [
            "发行前核对（请在提交当天完成）",
            "[ ] 已人工试听全曲，确认人声、歌词、结构和结尾。",
            "[ ] 已核对当前音乐模型/套餐的商业使用条款。",
            "[ ] 已确认所有上传素材、歌词、声音与封面拥有目标发行所需权利。",
            "[ ] 已按发行商要求准备真实无损母带或确认其接受当前原始文件。",
            "[ ] 已准备封面、艺人/作词/作曲/演唱署名、发行日期、地区和必要编码。",
            "[ ] 已理解本包提供的是可审计创作证据，不是著作权登记证书或平台过审证明。",
            "",
            f"当前 Take：{take.id}",
        ]
    ) + "\n"


__all__ = ["ReleasePackageArtifact", "ReleasePackageError", "build_release_package"]
