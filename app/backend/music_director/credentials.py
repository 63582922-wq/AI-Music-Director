from __future__ import annotations

import getpass
import os
import subprocess
from dataclasses import dataclass


class CredentialStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class EnvironmentCredentialStore:
    """Read a cloud-managed credential without ever persisting it in the app.

    Render stores the secret in its environment configuration.  The application
    deliberately has no write path for it: a browser request must never be able
    to replace a production Provider key.
    """

    environment_variable: str

    def available(self) -> bool:
        return True

    def get(self) -> str | None:
        value = os.environ.get(self.environment_variable)
        normalized = (value or "").strip()
        return normalized or None

    def set(self, secret: str) -> None:
        del secret
        raise CredentialStoreError(
            "This deployment reads credentials from its managed environment; "
            "change the key in Render instead of sending it through the browser"
        )


def credential_storage_kind() -> str:
    """Expose only the storage category, never a storage location or secret."""

    if os.environ.get("AMD_CREDENTIAL_STORAGE", "").strip().lower() == "environment":
        return "render_environment"
    return "macos_keychain"


@dataclass(frozen=True)
class MacOSKeychainCredentialStore:
    """Store provider secrets in the user's login Keychain, never in project files."""

    service: str = "com.cft.ai-music-director.deepseek-api-key"
    account: str = getpass.getuser()
    security_binary: str = "/usr/bin/security"

    def available(self) -> bool:
        return os.path.isfile(self.security_binary) and os.access(self.security_binary, os.X_OK)

    def get(self) -> str | None:
        if not self.available():
            return None
        try:
            result = subprocess.run(
                [
                    self.security_binary,
                    "find-generic-password",
                    "-a",
                    self.account,
                    "-s",
                    self.service,
                    "-w",
                ],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            # A temporary macOS process/Keychain failure leaves this provider
            # unavailable for one preflight; it must never crash the API.
            return None
        if result.returncode != 0:
            return None
        secret = result.stdout.strip()
        return secret or None

    def set(self, secret: str) -> None:
        value = secret.strip()
        if not value:
            raise CredentialStoreError("API key cannot be empty")
        if not self.available():
            raise CredentialStoreError("macOS Keychain is unavailable")

        # `security -w` as the last option prompts twice. Supplying both prompt
        # answers over stdin keeps the secret out of argv, shell history, files,
        # application logs, and API responses.
        result = subprocess.run(
            [
                self.security_binary,
                "add-generic-password",
                "-U",
                "-a",
                self.account,
                "-s",
                self.service,
                "-w",
            ],
            input=f"{value}\n{value}\n",
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
        if result.returncode != 0:
            raise CredentialStoreError("Could not save the API key to macOS Keychain")
