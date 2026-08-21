#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backend.music_director.agent_engine import OpenAIAgentEngine
from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import CreateProjectRequest
from app.backend.music_director.quality import QualityGateError, validate_direction_outputs


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run AI Music Director golden-scenario evaluation")
    result.add_argument("--engine", choices=["heuristic", "openai", "deepseek"], default="heuristic")
    result.add_argument("--model")
    result.add_argument("--output", type=Path)
    return result


async def evaluate(engine_name: str, model: str | None) -> dict:
    scenarios = json.loads((ROOT / "evals" / "golden-scenarios.json").read_text(encoding="utf-8"))
    agent_engine = None
    if engine_name == "openai":
        agent_engine = OpenAIAgentEngine(model=model)
    elif engine_name == "deepseek":
        agent_engine = DeepSeekAgentEngine(model=model)
    if agent_engine is not None and agent_engine.availability() != "READY":
        return {
            "status": "BLOCKED_BY_CREDENTIAL",
            "engine": engine_name,
            "model": agent_engine.model,
            "cases": [],
            "note": "Configure the provider credential locally; never paste it into chat or commit it.",
        }

    cases: list[dict] = []
    for raw in scenarios:
        request = CreateProjectRequest.model_validate({key: value for key, value in raw.items() if key != "id"})
        project_id = str(uuid4())
        run_id = str(uuid4())
        try:
            if engine_name == "heuristic":
                run = HeuristicMusicEngine().direct(project_id, request, run_id=run_id)
            else:
                run = await agent_engine.direct(project_id, request, run_id)
            validate_direction_outputs(request, run.outputs)
            cases.append(
                {
                    "scenario_id": raw["id"],
                    "status": "PASS",
                    "run": run.model_dump(mode="json"),
                }
            )
        except QualityGateError as exc:
            cases.append({"scenario_id": raw["id"], "status": "FAIL", "failures": exc.failures})
        except Exception as exc:
            cases.append(
                {
                    "scenario_id": raw["id"],
                    "status": "ERROR",
                    "error": (str(exc).strip() or exc.__class__.__name__)[:500],
                }
            )
    passed = sum(case["status"] == "PASS" for case in cases)
    return {
        "status": "PASS" if passed == len(cases) else "FAIL",
        "engine": engine_name,
        "model": agent_engine.model if agent_engine is not None else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": {"passed": passed, "total": len(cases)},
        "cases": cases,
    }


def main() -> int:
    args = parser().parse_args()
    report = asyncio.run(evaluate(args.engine, args.model))
    output = args.output or ROOT / "data" / "evals" / f"{args.engine}-latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "status": report["status"], **report.get("summary", {})}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
