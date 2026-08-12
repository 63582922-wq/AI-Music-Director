import json
from pathlib import Path

from app.backend.music_director.main import app
from app.backend.music_director.version import __version__


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_application_surfaces_share_the_canonical_version() -> None:
    frontend_package = json.loads(
        (PROJECT_ROOT / "app" / "frontend" / "package.json").read_text(encoding="utf-8")
    )
    frontend_lock = json.loads(
        (PROJECT_ROOT / "app" / "frontend" / "package-lock.json").read_text(
            encoding="utf-8"
        )
    )

    assert app.version == __version__
    assert frontend_package["version"] == __version__
    assert frontend_lock["version"] == __version__
    assert frontend_lock["packages"][""]["version"] == __version__
