"""Persisted provider voice identities.

Only provider metadata is retained here.  The uploaded sample is sent to the
provider and is not copied into the project archive by this product.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class VoiceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    name: str = Field(min_length=1, max_length=120)
    provider: str = "mureka"
    provider_voice_id: str = Field(min_length=1, max_length=256)
    sample_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_filename: str = Field(min_length=1, max_length=240)
    rights_confirmed: bool
    created_at: datetime
    status: str = "ACTIVE"


class VoiceProfileStore:
    """Small atomic JSON store independent from project schema migrations."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[VoiceProfile]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [VoiceProfile.model_validate(item) for item in raw]
        except Exception as exc:
            raise RuntimeError("声音库记录无法读取") from exc

    def get(self, profile_id: str) -> VoiceProfile | None:
        return next((item for item in self.list() if item.id == profile_id), None)

    def add(
        self,
        *,
        name: str,
        provider_voice_id: str,
        sample_filename: str,
        sample_bytes: bytes,
        rights_confirmed: bool,
    ) -> VoiceProfile:
        if not rights_confirmed:
            raise ValueError("创建声音前必须确认你拥有录音和声音的使用权")
        safe_name = " ".join(name.split())
        if not safe_name:
            raise ValueError("请给这个声音起一个名字")
        # The provider ID is the stable selectable identity.  Keeping the same
        # ID in the project source makes the frozen generation payload auditable
        # without a second mutable lookup at paid-submission time.
        profile = VoiceProfile(
            id=provider_voice_id,
            name=safe_name,
            provider="mureka",
            provider_voice_id=provider_voice_id,
            sample_sha256=hashlib.sha256(sample_bytes).hexdigest(),
            sample_filename=Path(sample_filename).name[:240] or "voice-sample.mp3",
            rights_confirmed=True,
            created_at=datetime.now(timezone.utc),
        )
        profiles = self.list()
        profiles.append(profile)
        self._save(profiles)
        return profile

    def remove(self, profile_id: str) -> VoiceProfile:
        profiles = self.list()
        for index, profile in enumerate(profiles):
            if profile.id == profile_id:
                removed = profile.model_copy(update={"status": "REVOKED"})
                profiles[index] = removed
                self._save(profiles)
                return removed
        raise KeyError(profile_id)

    def _save(self, profiles: list[VoiceProfile]) -> None:
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        payload = json.dumps(
            [item.model_dump(mode="json") for item in profiles],
            ensure_ascii=False,
            indent=2,
        )
        try:
            temporary.write_text(payload + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)


__all__ = ["VoiceProfile", "VoiceProfileStore"]
