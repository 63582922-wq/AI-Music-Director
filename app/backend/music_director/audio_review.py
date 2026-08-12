"""Capability gate for semantic audio review providers.

Generation, TTS, voice cloning, file upload, and visual understanding are not
substitutes for a provider endpoint that can analyze arbitrary audio with
time-grounded evidence.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol

from .models import AudioReviewCapability


class AudioReviewAdapter(Protocol):
    adapter_id: str

    def capability(self) -> AudioReviewCapability: ...


def audio_review_capabilities() -> list[AudioReviewCapability]:
    checked_at = datetime.now(timezone.utc)
    return [
        AudioReviewCapability(
            adapter_id="minimax-general-audio-review",
            provider="minimax",
            status="UNAVAILABLE",
            benchmark_status="NOT_RUN",
            supported_tasks=[],
            checked_at=checked_at,
            boundary=(
                "当前已接入的 MiniMax 能力是视觉分析、音乐生成，以及供应商另行提供的语音能力；"
                "项目未发现并验证可对任意音乐文件进行时间定位听评的通用音频理解端点。"
                "因此不能运行节奏、结构、歌词或演唱 benchmark，也不能写入 model_analysis 证据。"
            ),
        )
    ]


__all__ = ["AudioReviewAdapter", "audio_review_capabilities"]
