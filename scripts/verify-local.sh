#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_python="${HOME}/Library/Application Support/AI Music Director/venv/bin/python"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="${PYTHON_BIN}"
elif [[ -x "${runtime_python}" ]]; then
  python_bin="${runtime_python}"
elif command -v python3.11 >/dev/null 2>&1; then
  python_bin="$(command -v python3.11)"
elif command -v python3 >/dev/null 2>&1; then
  python_bin="$(command -v python3)"
else
  echo "No usable Python runtime found. Set PYTHON_BIN explicitly." >&2
  exit 1
fi
verification_dir="$(mktemp -d)"
trap 'rm -rf "${verification_dir}"' EXIT

cd "${project_root}"
if ! "${python_bin}" -c 'import fastapi, pydantic, pytest' >/dev/null 2>&1; then
  echo "Python runtime is incomplete or unavailable: ${python_bin}" >&2
  echo "Set PYTHON_BIN to the deployed AI Music Director venv." >&2
  exit 1
fi

export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${verification_dir}/pycache}"
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"

"${python_bin}" scripts/check-version.py
"${python_bin}" -m pytest -p no:cacheprovider
"${python_bin}" scripts/run-evals.py --engine heuristic

AMD_DATA_DIR="${verification_dir}/projects" "${python_bin}" -m app.backend.music_director.cli create \
  --title "Open Creation Verification" \
  --inspiration "从一个模糊节奏与一句未完成的话开始探索作品形态，不预设是否需要人声" \
  --creation-mode undecided \
  --intent "自由音乐创作" \
  --duration 90 \
  --vocals undecided > "${verification_dir}/draft.json"

project_id="$("${python_bin}" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["id"])' "${verification_dir}/draft.json")"

# The engine is deliberately explicit. This verification must never fall through
# to DeepSeek, OpenAI, or any external music-generation provider.
AMD_DATA_DIR="${verification_dir}/projects" "${python_bin}" -m app.backend.music_director.cli run \
  "${project_id}" \
  --engine heuristic > "${verification_dir}/run.json"

"${python_bin}" - "${verification_dir}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
draft = json.loads((root / "draft.json").read_text(encoding="utf-8"))
run = json.loads((root / "run.json").read_text(encoding="utf-8"))
files = list((root / "projects").glob("*.json"))
assert len(files) == 1, files
persisted = json.loads(files[0].read_text(encoding="utf-8"))

assert draft["status"] == "DRAFT"
assert draft["generation_status"] == "NOT_CONNECTED"
assert draft["source"]["creation_mode"] == "undecided"
assert draft["source"]["vocals"] == "undecided"
assert draft["runs"] == []

assert run["status"] == "SUCCEEDED"
assert run["engine"] == "heuristic"
assert run["model"] is None
assert run["usage"]["requests"] == 0
assert run["usage"]["total_tokens"] == 0
assert run["usage"]["estimated_cost_usd"] is None
package = run["outputs"]["generation_package"]
assert package["adapter_mode"] == "manual_only"
assert package["generation_status"] == "NOT_CONNECTED"
assert package["vocal_status"] == "undecided"
assert "人声角色未决" in package["prompt_zh"]
assert "Vocal role remains undecided" in package["prompt_en"]

assert persisted["id"] == draft["id"] == run["project_id"]
assert persisted["status"] == "READY_FOR_REVIEW"
assert persisted["generation_status"] == "NOT_CONNECTED"
assert persisted["runs"][-1]["id"] == run["id"]
print(
    "verified: version, tests, evals, DRAFT creation, explicit zero-request heuristic run, "
    "undecided vocal contract, physical JSON artifact, and manual handoff package state"
)
PY

if [[ "${VERIFY_FRONTEND:-1}" == "1" ]]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "npm is required for frontend verification; set VERIFY_FRONTEND=0 to skip explicitly." >&2
    exit 1
  fi
  npm --prefix app/frontend run typecheck
fi
