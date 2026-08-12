from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .models import CreateProjectRequest, StartRunRequest
from .repository import JsonProjectRepository, ProjectNotFoundError
from .service import MusicDirectorService


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Music Director Phase 1 CLI")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("AMD_DATA_DIR", str(PROJECT_ROOT / "data" / "projects")),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create", help="Create a reviewable music direction project")
    create.add_argument("--title", required=True)
    create.add_argument("--inspiration", required=True)
    create.add_argument(
        "--creation-mode",
        choices=[
            "undecided",
            "vocal_song",
            "instrumental_music",
            "screen_score",
            "game_score",
            "functional_music",
            "remix_arrangement",
            "experimental_sound",
        ],
        default="undecided",
    )
    create.add_argument("--intent", default="自由音乐创作")
    create.add_argument("--keyword", action="append", default=[])
    create.add_argument("--duration", type=int, default=180)
    create.add_argument("--vocals", choices=["instrumental", "vocal", "undecided"], default="undecided")
    create.add_argument("--lyrics-language", default="跟随创作描述")
    create.add_argument("--lyrics-seed")
    create.add_argument("--vocal-direction")
    create.add_argument("--reference-notes")

    subparsers.add_parser("list", help="List local projects")
    show = subparsers.add_parser("show", help="Print one project as JSON")
    show.add_argument("project_id")
    run = subparsers.add_parser("run", help="Run a versioned music-direction engine")
    run.add_argument("project_id")
    run.add_argument(
        "--engine",
        choices=["heuristic", "openai", "deepseek", "minimax_m3", "creative_agent"],
        default="heuristic",
    )
    run.add_argument("--model")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    service = MusicDirectorService(JsonProjectRepository(args.data_dir))

    if args.command == "create":
        request = CreateProjectRequest(
            title=args.title,
            inspiration=args.inspiration,
            creation_mode=args.creation_mode,
            intent=args.intent,
            keywords=args.keyword,
            target_duration_seconds=args.duration,
            vocals=args.vocals,
            lyrics_language=args.lyrics_language,
            lyrics_seed=args.lyrics_seed,
            vocal_direction=args.vocal_direction,
            reference_notes=args.reference_notes,
        )
        project = service.create_project(request)
        print(project.model_dump_json(indent=2))
        return 0

    if args.command == "list":
        print(json.dumps([project.model_dump(mode="json") for project in service.list_projects()], indent=2, ensure_ascii=False))
        return 0

    if args.command == "run":
        run = service.create_run(args.project_id, StartRunRequest(engine=args.engine, model=args.model))
        completed = asyncio.run(service.execute_run(args.project_id, run.id))
        print(completed.model_dump_json(indent=2))
        return 0 if completed.status == "SUCCEEDED" else 3

    try:
        project = service.get_project(args.project_id)
    except ProjectNotFoundError:
        print(json.dumps({"error": "project_not_found", "id": args.project_id}, ensure_ascii=False))
        return 2
    print(project.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
