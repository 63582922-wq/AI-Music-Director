from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.credentials import (
    CredentialStoreError,
    EnvironmentCredentialStore,
    credential_storage_kind,
)


def test_environment_credential_store_reads_only_its_own_managed_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RENDER_TEST_KEY", " managed-secret ")
    store = EnvironmentCredentialStore("RENDER_TEST_KEY")

    assert store.available() is True
    assert store.get() == "managed-secret"
    with pytest.raises(CredentialStoreError, match="managed environment"):
        store.set("browser-secret")


def test_render_storage_mode_is_explicit_and_never_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AMD_CREDENTIAL_STORAGE", raising=False)
    assert credential_storage_kind() == "macos_keychain"
    monkeypatch.setenv("AMD_CREDENTIAL_STORAGE", "environment")
    assert credential_storage_kind() == "render_environment"


def test_cloud_mode_blocks_browser_credential_writes_without_changing_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_storage = main.CREDENTIAL_STORAGE
    original_store = main.minimax_m3_credential_store
    try:
        main.CREDENTIAL_STORAGE = "render_environment"
        main.minimax_m3_credential_store = EnvironmentCredentialStore("RENDER_TEST_KEY")
        monkeypatch.setenv("RENDER_TEST_KEY", "managed-secret")
        with TestClient(main.app) as client:
            response = client.put(
                "/api/providers/minimax_m3/credential",
                json={"api_key": "browser-attempt-key"},
            )
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "CLOUD_CREDENTIAL_MANAGED"
        assert main.minimax_m3_credential_store.get() == "managed-secret"
    finally:
        main.CREDENTIAL_STORAGE = original_storage
        main.minimax_m3_credential_store = original_store


def test_render_blueprint_declares_private_api_persistent_data_and_secret_placeholders() -> None:
    content = (Path(__file__).resolve().parents[1] / "render.yaml").read_text(
        encoding="utf-8"
    )
    assert "type: pserv" in content
    assert "mountPath: /var/data/ai-music-director" in content
    assert "AMD_CREDENTIAL_STORAGE" in content
    assert "value: environment" in content
    for key in (
        "MINIMAX_M3_API_KEY",
        "DEEPSEEK_API_KEY",
        "ELEVENLABS_API_KEY",
        "MINIMAX_TOKEN_PLAN_API_KEY",
        "MUREKA_API_KEY",
        "STABILITY_API_KEY",
        "SUNOAPI_ORG_API_KEY",
        "AMD_DEPLOY_ACCESS_TOKEN",
    ):
        assert f"key: {key}\n        sync: false" in content
