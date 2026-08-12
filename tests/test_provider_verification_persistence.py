from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.backend.music_director import main
from app.backend.music_director.eleven_music_adapter import (
    ElevenMusicRejectedError,
    ElevenMusicSubscriptionVerification,
    ElevenMusicVerificationError,
)
from app.backend.music_director.minimax_music_adapter import (
    MiniMaxMusicRejectedError,
    MiniMaxTokenPlanVerification,
)
from app.backend.music_director.models import ProviderStatus
from app.backend.music_director.mureka_music_adapter import (
    MurekaBillingVerification,
)
from app.backend.music_director.provider_verification import (
    ProviderVerificationEvidenceStore,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService
from app.backend.music_director.stable_audio_adapter import (
    StableAudioBalanceVerification,
)
from app.backend.music_director.sunoapi_adapter import (
    SunoApiCreditVerification,
    SunoApiVerificationError,
)


VERIFIED_AT = datetime(2026, 8, 9, 8, 30, tzinfo=timezone.utc)
KEY_A = "provider-secret-key-A-0123456789"
KEY_B = "provider-secret-key-B-9876543210"


@dataclass
class _MutableClock:
    value: datetime

    def __call__(self) -> datetime:
        return self.value


class _OfflineVerificationAdapter:
    base_url = "https://provider.invalid"

    def __init__(self, credential: str | None, verification: object) -> None:
        self.credential = credential
        self.verification = verification
        self.error: Exception | None = None
        self.verify_calls = 0

    def api_key(self) -> str | None:
        return self.credential

    def credentials_available(self) -> bool:
        return bool(self.credential)

    async def _verify(self):
        self.verify_calls += 1
        if self.error is not None:
            raise self.error
        return self.verification

    async def verify_subscription(self):
        return await self._verify()

    async def verify_token_plan(self):
        return await self._verify()

    async def verify_billing(self):
        return await self._verify()

    async def verify_balance(self):
        return await self._verify()

    async def verify_credits(self):
        return await self._verify()


PROVIDER_CASES = (
    (
        "eleven_music",
        "eleven_music_adapter",
        "verify_eleven_music_provider",
        "_eleven_status",
        ElevenMusicSubscriptionVerification(
            tier="creator",
            status="active",
            verified_at=VERIFIED_AT,
        ),
    ),
    (
        "minimax_music",
        "minimax_music_adapter",
        "verify_minimax_music_provider",
        "_minimax_status",
        MiniMaxTokenPlanVerification(verified_at=VERIFIED_AT),
    ),
    (
        "mureka_music",
        "mureka_music_adapter",
        "verify_mureka_music_provider",
        "_mureka_status",
        MurekaBillingVerification(
            status="active",
            verified_at=VERIFIED_AT,
        ),
    ),
    (
        "stable_audio",
        "stable_audio_adapter",
        "verify_stable_audio_provider",
        "_stable_audio_status",
        StableAudioBalanceVerification(
            status="active",
            verified_at=VERIFIED_AT,
        ),
    ),
    (
        "sunoapi_org",
        "sunoapi_adapter",
        "verify_sunoapi_provider",
        "_sunoapi_status",
        SunoApiCreditVerification(
            available_credits=4321,
            verified_at=VERIFIED_AT,
        ),
    ),
)


def _service(
    tmp_path: Path,
    adapter_parameter: str,
    adapter: _OfflineVerificationAdapter,
    *,
    store: ProviderVerificationEvidenceStore | None = None,
) -> MusicDirectorService:
    return MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        provider_verification_store=store,
        **{adapter_parameter: adapter},
    )


@pytest.mark.parametrize(
    ("provider", "adapter_parameter", "verify_method", "status_method", "result"),
    PROVIDER_CASES,
)
def test_read_only_verification_survives_restart_for_same_key_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    adapter_parameter: str,
    verify_method: str,
    status_method: str,
    result: object,
) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    first_adapter = _OfflineVerificationAdapter(KEY_A, result)
    first = _service(
        tmp_path,
        adapter_parameter,
        first_adapter,
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )

    verified = asyncio.run(getattr(first, verify_method)())
    assert verified.verified_at == VERIFIED_AT
    assert first_adapter.verify_calls == 1

    restarted_adapter = _OfflineVerificationAdapter(KEY_A, result)
    restarted = _service(
        tmp_path,
        adapter_parameter,
        restarted_adapter,
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    monkeypatch.setattr(main, "service", restarted)
    status: ProviderStatus = getattr(main, status_method)()

    assert status.runtime_status == "CREDENTIAL_VERIFIED"
    assert status.last_verified_at == VERIFIED_AT
    assert restarted_adapter.verify_calls == 0
    assert status.verification_boundary


@pytest.mark.parametrize(
    ("provider", "adapter_parameter", "verify_method", "_status_method", "result"),
    PROVIDER_CASES,
)
def test_changed_or_missing_key_cannot_reuse_verification_evidence(
    tmp_path: Path,
    provider: str,
    adapter_parameter: str,
    verify_method: str,
    _status_method: str,
    result: object,
) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    first = _service(
        tmp_path,
        adapter_parameter,
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    asyncio.run(getattr(first, verify_method)())

    changed = _service(
        tmp_path,
        adapter_parameter,
        _OfflineVerificationAdapter(KEY_B, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    missing = _service(
        tmp_path,
        adapter_parameter,
        _OfflineVerificationAdapter(None, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )

    assert changed.provider_verification(provider) is None
    assert missing.provider_verification(provider) is None


def test_expired_evidence_is_not_restored(tmp_path: Path) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    result = MiniMaxTokenPlanVerification(verified_at=VERIFIED_AT)
    first = _service(
        tmp_path,
        "minimax_music_adapter",
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(
            store_path,
            ttl=timedelta(hours=24),
            clock=clock,
        ),
    )
    asyncio.run(first.verify_minimax_music_provider())

    clock.value = VERIFIED_AT + timedelta(hours=24, seconds=1)
    restarted = _service(
        tmp_path,
        "minimax_music_adapter",
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(
            store_path,
            ttl=timedelta(hours=24),
            clock=clock,
        ),
    )

    assert restarted.provider_verification("minimax_music") is None


def test_transient_failure_preserves_unexpired_last_success(tmp_path: Path) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    result = ElevenMusicSubscriptionVerification(
        tier="creator",
        status="active",
        verified_at=VERIFIED_AT,
    )
    adapter = _OfflineVerificationAdapter(KEY_A, result)
    service = _service(
        tmp_path,
        "eleven_music_adapter",
        adapter,
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    asyncio.run(service.verify_eleven_music_provider())
    adapter.error = ElevenMusicVerificationError(
        "temporary network outage",
        code="VERIFICATION_NETWORK_ERROR",
    )

    with pytest.raises(ElevenMusicVerificationError):
        asyncio.run(service.verify_eleven_music_provider())

    restarted = _service(
        tmp_path,
        "eleven_music_adapter",
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    evidence = restarted.provider_verification("eleven_music")
    assert evidence is not None
    assert evidence.verified_at == VERIFIED_AT


def test_auth_rejection_invalidates_last_success(tmp_path: Path) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    result = ElevenMusicSubscriptionVerification(
        tier="creator",
        status="active",
        verified_at=VERIFIED_AT,
    )
    adapter = _OfflineVerificationAdapter(KEY_A, result)
    service = _service(
        tmp_path,
        "eleven_music_adapter",
        adapter,
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    asyncio.run(service.verify_eleven_music_provider())
    adapter.error = ElevenMusicRejectedError(
        "credential rejected",
        code="INVALID_API_KEY",
        status_code=401,
    )

    with pytest.raises(ElevenMusicRejectedError):
        asyncio.run(service.verify_eleven_music_provider())

    restarted = _service(
        tmp_path,
        "eleven_music_adapter",
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    assert restarted.provider_verification("eleven_music") is None


@pytest.mark.parametrize(
    ("provider", "adapter_parameter", "verify_method", "result", "error"),
    (
        (
            "minimax_music",
            "minimax_music_adapter",
            "verify_minimax_music_provider",
            MiniMaxTokenPlanVerification(verified_at=VERIFIED_AT),
            MiniMaxMusicRejectedError(
                "credential rejected in provider envelope",
                code="MINIMAX_1004",
                status_code=200,
            ),
        ),
        (
            "sunoapi_org",
            "sunoapi_adapter",
            "verify_sunoapi_provider",
            SunoApiCreditVerification(
                available_credits=4321,
                verified_at=VERIFIED_AT,
            ),
            SunoApiVerificationError(
                "credential rejected in provider envelope",
                code="CREDENTIAL_REJECTED",
                status_code=200,
            ),
        ),
    ),
)
def test_provider_envelope_auth_rejection_invalidates_last_success(
    tmp_path: Path,
    provider: str,
    adapter_parameter: str,
    verify_method: str,
    result: object,
    error: Exception,
) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    adapter = _OfflineVerificationAdapter(KEY_A, result)
    service = _service(
        tmp_path,
        adapter_parameter,
        adapter,
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    asyncio.run(getattr(service, verify_method)())
    adapter.error = error

    with pytest.raises(type(error)):
        asyncio.run(getattr(service, verify_method)())

    restarted = _service(
        tmp_path,
        adapter_parameter,
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )
    assert restarted.provider_verification(provider) is None


def test_persisted_file_contains_no_secret_and_no_stale_credit_balance(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(VERIFIED_AT)
    store_path = tmp_path / "provider-verification-evidence.json"
    result = SunoApiCreditVerification(
        available_credits=4321,
        verified_at=VERIFIED_AT,
    )
    service = _service(
        tmp_path,
        "sunoapi_adapter",
        _OfflineVerificationAdapter(KEY_A, result),
        store=ProviderVerificationEvidenceStore(store_path, clock=clock),
    )

    live = asyncio.run(service.verify_sunoapi_provider())
    assert live.available_credits == 4321
    persisted_text = store_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert KEY_A not in persisted_text
    assert "credential_fingerprint" in persisted_text
    assert "available_credits" not in persisted_text
    assert persisted["providers"]["sunoapi_org"]["provider"] == "sunoapi_org"

    restored = service.provider_verification("sunoapi_org")
    assert restored is not None
    assert restored.available_credits is None
