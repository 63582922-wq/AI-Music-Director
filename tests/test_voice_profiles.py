import asyncio

import pytest

from app.backend.music_director.mureka_music_adapter import (
    MurekaMusicAdapter,
    MurekaMusicPayloadError,
)
from app.backend.music_director.voice_profiles import VoiceProfileStore


def test_voice_profile_store_keeps_metadata_and_revokes_atomically(tmp_path):
    store = VoiceProfileStore(tmp_path / "voice-profiles.json")
    profile = store.add(
        name="  我的主唱  ",
        provider_voice_id="vocal-123",
        sample_filename="../sample.mp3",
        sample_bytes=b"owned-sample",
        rights_confirmed=True,
    )

    assert profile.name == "我的主唱"
    assert profile.sample_filename == "sample.mp3"
    assert profile.status == "ACTIVE"
    assert store.get("vocal-123") == profile

    revoked = store.remove("vocal-123")
    assert revoked.status == "REVOKED"
    assert store.list() == [revoked]


def test_voice_profile_store_requires_rights(tmp_path):
    store = VoiceProfileStore(tmp_path / "voice-profiles.json")
    with pytest.raises(ValueError, match="使用权"):
        store.add(
            name="没有授权",
            provider_voice_id="vocal-unauthorized",
            sample_filename="sample.mp3",
            sample_bytes=b"sample",
            rights_confirmed=False,
        )


def test_mureka_voice_clone_rejects_invalid_files_before_network():
    adapter = MurekaMusicAdapter()
    with pytest.raises(MurekaMusicPayloadError) as caught:
        asyncio.run(
            adapter.clone_vocal(
                sample_filename="sample.wav",
                sample_bytes=b"sample",
                description="test",
            )
        )
    assert "VOCAL_SAMPLE_FORMAT_UNSUPPORTED" in str(caught.value)
