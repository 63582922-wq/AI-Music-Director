"""Evidence-bound, local quality checks for generated music Takes."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .models import (
    CreativeProject,
    DirectionRun,
    GenerationTake,
    MusicQualityAssessment,
)


def _db(value: float) -> float:
    return 20 * math.log10(max(value, 1e-6))


def assess_music_quality(
    project: CreativeProject,
    run: DirectionRun,
    take: GenerationTake,
) -> MusicQualityAssessment:
    """Score only what local physical evidence can support.

    This intentionally does not pretend to hear emotion, pronunciation or
    musical taste. Those questions are listed as not assessed and remain part
    of the listening/revision loop.
    """
    analysis = take.deterministic_audio_analysis
    if analysis is None:
        return MusicQualityAssessment(
            status="NOT_ASSESSED",
            physical_score=0,
            dimensions={"physical_evidence": 0},
            not_assessed=["dynamic arc", "vocal expression", "lyric intelligibility"],
            next_experiment_variable="先完成本地物理音频分析",
            expected_change="获得可复核的电平、静音、削波与能量变化证据",
            evidence_boundary="没有物理分析时，系统不对音频质量作任何推断。",
            assessed_at=datetime.now(timezone.utc),
        )

    score = 100
    risks: list[str] = []
    observed: list[str] = []

    duration_target = project.source.target_duration_seconds
    actual_duration = take.duration_seconds or 0
    duration_delta = abs(actual_duration - duration_target)
    duration_score = max(0, round(100 - min(100, duration_delta / max(duration_target, 1) * 180)))
    if duration_delta <= max(2, duration_target * 0.05):
        observed.append(f"实测时长 {actual_duration:.1f}s 接近项目目标 {duration_target}s")
    else:
        score -= 20
        risks.append(f"实测时长 {actual_duration:.1f}s 与目标 {duration_target}s 偏差较大")

    signal_score = 100
    if analysis.clipping_fraction >= 0.001:
        signal_score -= 35
        score -= 20
        risks.append(f"检测到削波候选（{analysis.clipping_fraction:.3%}）")
    if analysis.silence_fraction >= 0.15:
        signal_score -= 20
        score -= 10
        risks.append(f"静音比例偏高（{analysis.silence_fraction:.3%}）")
    if not risks or analysis.clipping_fraction < 0.001:
        observed.append(
            f"信号健康：Peak {analysis.peak_dbfs:.1f} dBFS，RMS {analysis.rms_dbfs:.1f} dBFS"
        )

    envelope = [value for value in analysis.waveform_peak_envelope if value > 1e-5]
    energy_range_db = _db(max(envelope) / max(min(envelope), 1e-6)) if envelope else 0
    dynamic_score = max(0, min(100, round(energy_range_db * 12)))
    if energy_range_db < 4 and duration_target >= 30:
        score -= 25
        risks.append(
            f"全曲能量变化候选仅约 {energy_range_db:.1f} dB，可能出现‘比较平’；需要人工试听确认"
        )
    else:
        observed.append(f"能量包络变化候选约 {energy_range_db:.1f} dB")

    # Tempo agreement: compare the planned Music DNA bpm (when present) with the
    # deterministic BPM estimate. Both are estimates; we never claim the audio
    # is "at" a tempo, only that the evidence supports or questions the plan.
    planned_bpm = None
    if run.outputs.music_dna is not None:
        planned_bpm = run.outputs.music_dna.bpm
    bpm_estimate = analysis.bpm_estimate
    tempo_score = 100
    if bpm_estimate is not None and planned_bpm is not None:
        measured = bpm_estimate.value
        if measured > 0:
            ratio = max(measured, planned_bpm) / min(measured, planned_bpm)
            # Accept exact match or a clean 2x/0.5x (octave-equivalent) match.
            if ratio <= 1.08 or (1.9 <= ratio <= 2.1) or (0.475 <= ratio <= 0.525):
                observed.append(
                    f"实测 BPM 候选 {measured:.0f} 与方案 BPM {planned_bpm} 相容"
                )
            else:
                tempo_score = max(0, 100 - round(min(60, (ratio - 1) * 100)))
                score -= 15
                risks.append(
                    f"实测 BPM 候选 {measured:.0f} 与方案 BPM {planned_bpm} 不一致，"
                    "可能是拍速偏差或自相关半速/倍速歧义，需要人工试听确认"
                )
    elif bpm_estimate is not None and planned_bpm is None:
        observed.append(f"实测 BPM 候选 {bpm_estimate.value:.0f}（方案未声明 BPM，仅作参考）")

    arrangement = run.outputs.arrangement
    boundary_count = len(analysis.section_boundary_candidates)
    structure_score = max(0, min(100, 50 + min(50, boundary_count * 8)))
    if arrangement and boundary_count == 0 and len(arrangement) >= 3:
        risks.append("方案包含多个段落，但本地能量跳变没有形成可定位的边界候选")
        score -= 10
    else:
        observed.append(f"本地检测到 {boundary_count} 个两秒 RMS 边界候选")

    score = max(0, min(100, score))
    not_assessed = ["情绪是否动人", "人声音色/咬字", "歌词可唱性", "和声与配器审美"]
    vocal_required = (
        project.source.creation_mode == "vocal_song"
        or project.source.vocals == "vocal"
        or run.outputs.vocal_design is not None
    )
    if vocal_required:
        next_variable = "人声戏剧弧线与咬字层次"
        expected_change = "试听时重点比较主歌到副歌的力度、音区和字头清晰度，不先改歌词含义。"
    elif any("比较平" in item for item in risks):
        next_variable = "段落能量弧线"
        expected_change = "下一版只改变段落能量、密度与转场对比，预计能听到更明确的推进与释放。"
    else:
        next_variable = "根据试听反馈只改变一个音乐变量"
        expected_change = "让下一版成为可比较的实验，而不是随机重做。"

    return MusicQualityAssessment(
        status="PHYSICAL_ATTENTION" if risks else "PHYSICAL_PASS",
        physical_score=score,
        dimensions={
            "duration_fit": duration_score,
            "signal_health": max(0, signal_score),
            "dynamic_contrast_candidate": dynamic_score,
            "tempo_agreement_candidate": max(0, tempo_score),
            "section_boundary_candidate": structure_score,
        },
        observed_facts=observed,
        risks=risks,
        not_assessed=not_assessed,
        next_experiment_variable=next_variable,
        expected_change=expected_change,
        evidence_boundary=(
            "本地 ffmpeg/PCM 特征只能证明物理信号、时长与能量变化候选；"
            "不能证明好听、情绪成立、人声自然或歌词可唱，最终判断仍需人工试听。"
        ),
        assessed_at=datetime.now(timezone.utc),
    )

