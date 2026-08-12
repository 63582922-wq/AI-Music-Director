"""Cross-aggregate eligibility rules for Audio Evidence markers.

Physical file size and checksum are still validated by ``AudioAssetStore`` at
the application write boundary. This module only establishes lineage and time
range eligibility; it never claims to have listened to the audio.
"""

from __future__ import annotations

from .audio_timeline import AudioTimeline, AudioTimelineError
from .models import AudioEvidenceMarker, CreativeProject, GenerationTake


class AudioEvidenceContractError(ValueError):
    pass


def validate_audio_evidence_candidate(
    project: CreativeProject,
    marker: AudioEvidenceMarker,
) -> GenerationTake:
    if marker.project_id != project.id:
        raise AudioEvidenceContractError("audio evidence project lineage does not match")
    take = next((item for item in project.takes if item.id == marker.take_id), None)
    if take is None:
        raise AudioEvidenceContractError("audio evidence take is not registered in the project")
    if take.project_id != project.id:
        raise AudioEvidenceContractError("registered take project lineage does not match")
    try:
        timeline = AudioTimeline.from_take(take)
    except AudioTimelineError as exc:
        raise AudioEvidenceContractError(str(exc)) from exc
    if not timeline.contains(start_ms=marker.start_ms, end_ms=marker.end_ms):
        raise AudioEvidenceContractError("audio evidence range exceeds the measured take duration")

    if take.origin == "generated_api":
        if not take.generation_job_id:
            raise AudioEvidenceContractError("generated take is missing generation job lineage")
        job = next(
            (item for item in project.generation_jobs if item.id == take.generation_job_id),
            None,
        )
        if (
            job is None
            or job.project_id != project.id
            or job.run_id != take.run_id
            or job.status != "VERIFIED"
            or take.id not in ({job.take_id} | set(job.take_ids))
            or job.request_sha256 != take.request_sha256
        ):
            raise AudioEvidenceContractError("generated take is not backed by a verified generation job")
    return take
