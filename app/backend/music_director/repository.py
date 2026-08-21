from __future__ import annotations

import os
import re
import json
import hashlib
import fcntl
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator, TypeVar
from uuid import NAMESPACE_URL, uuid4, uuid5

from .duration_policy import build_generation_duration_plan
from .models import ArrangementSection, CreateProjectRequest, CreativeProject


MutationResult = TypeVar("MutationResult")


class ProjectNotFoundError(LookupError):
    pass


class InvalidProjectIdError(ValueError):
    pass


class RepositoryDataError(RuntimeError):
    pass


class JsonProjectRepository:
    """Local Phase 1 repository using one atomic JSON file per aggregate."""

    PROJECT_ID_PATTERN = re.compile(r"^[0-9a-f-]{36}$")

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.trash_root = self.root / "_trash"
        self.trash_root.mkdir(parents=True, exist_ok=True)

    def assert_storage_ready(self) -> None:
        """Check that the repository directory is reachable without decoding projects.

        This is intentionally a readiness probe, not an aggregate-integrity
        audit.  Loading and validating every project belongs to the explicit
        project/media audit endpoints; doing it in ``/api/health`` can make a
        process health check compete with normal user requests.
        """

        try:
            if not self.root.is_dir():
                raise OSError("repository root is not a directory")
            with os.scandir(self.root) as entries:
                next(entries, None)
        except OSError as exc:
            raise RepositoryDataError("Project storage is not readable") from exc

    def save(self, project: CreativeProject) -> CreativeProject:
        destination = self._project_path(project.id)
        temporary = self.root / f".{project.id}.{uuid4().hex}.tmp"
        # Callers often update nested Pydantic objects with model_copy.  That
        # operation deliberately skips validation, so revalidate the complete
        # aggregate before an atomic replace can make a corrupted hash or
        # lineage record the only on-disk copy.
        validated = CreativeProject.model_validate(project.model_dump(mode="json"))
        payload = validated.model_dump_json(indent=2)
        try:
            temporary.write_text(payload + "\n", encoding="utf-8")
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return validated

    def get(self, project_id: str) -> CreativeProject:
        path = self._project_path(project_id)
        if not path.exists():
            raise ProjectNotFoundError(project_id)
        try:
            return self._decode(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RepositoryDataError(f"Project {project_id} cannot be validated") from exc

    def mutate(
        self,
        project_id: str,
        callback: Callable[[CreativeProject], MutationResult],
    ) -> MutationResult:
        """Read, mutate, and atomically replace one aggregate under a process-safe file lock."""

        self._project_path(project_id)
        lock_path = self.root / f".{project_id}.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                project = self.get(project_id)
                result = callback(project)
                self.save(project)
                return result
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def global_generation_lock(self) -> Iterator[None]:
        """Serialize external-generation claims across local server processes."""

        lock_path = self.root / ".external-generation.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def global_agent_lock(self) -> Iterator[None]:
        """Serialize Agent/Search admission across processes before project mutation."""

        lock_path = self.root / ".agent-runtime.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def list(self) -> list[CreativeProject]:
        projects: list[CreativeProject] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                projects.append(self._decode(path.read_text(encoding="utf-8")))
            except Exception as exc:
                raise RepositoryDataError(f"Project file {path.name} cannot be validated") from exc
        return sorted(projects, key=lambda project: project.updated_at, reverse=True)

    def recovery_candidate_ids(self) -> list[str]:
        """Find aggregates with in-process work without building every model graph.

        Startup recovery only needs projects containing an active Run, Search,
        Job, or Batch. Reading the raw status fields first keeps startup bounded
        as completed history grows; candidates are still fully validated before
        any state transition is written.
        """

        candidates: list[str] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                project_id = str(payload["id"])
                self._project_path(project_id)
                needs_recovery = (
                    any(
                        run.get("status") in {"QUEUED", "RUNNING"}
                        for run in payload.get("runs", [])
                    )
                    or any(
                        search_round.get("status") == "RUNNING"
                        for search_round in payload.get("search_rounds", [])
                    )
                    or any(
                        job.get("status") == "SUBMITTING"
                        for job in payload.get("generation_jobs", [])
                    )
                    or any(
                        batch.get("status") == "RUNNING"
                        for batch in payload.get("generation_batches", [])
                    )
                )
            except Exception as exc:
                raise RepositoryDataError(
                    f"Project file {path.name} cannot be inspected for recovery"
                ) from exc
            if needs_recovery:
                candidates.append(project_id)
        return candidates

    def trash(self, project_id: str, *, deleted_at: datetime | None = None) -> dict:
        """Move an aggregate into a private recoverable trash area.

        Registered media is intentionally left untouched.  This makes the
        operation reversible and prevents a failed provider reconciliation from
        turning a UI cleanup click into data loss.
        """
        source = self._project_path(project_id)
        if not source.exists():
            raise ProjectNotFoundError(project_id)
        project = self.get(project_id)
        target_dir = self.trash_root / project_id
        target_dir.mkdir(parents=True, exist_ok=False)
        deleted = deleted_at or datetime.now(timezone.utc)
        target = target_dir / "project.json"
        manifest = {
            "project_id": project.id,
            "title": project.source.title,
            "deleted_at": deleted.isoformat(),
            "purge_at": (deleted + timedelta(days=30)).isoformat(),
            "revision": project.revision,
            "run_count": len(project.runs),
            "take_count": len(project.takes),
            "has_external_submission": any(
                job.status in {"SUBMITTING", "UNKNOWN_SUBMISSION"}
                for job in project.generation_jobs
            ),
            "registered_media": [
                {"kind": asset.kind, "relative_path": asset.relative_path}
                for asset in project.source_assets
            ]
            + [
                {"kind": "take", "relative_path": take.relative_path}
                for take in project.takes
            ],
        }
        try:
            os.replace(source, target)
            (target_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            if target.exists() and not source.exists():
                os.replace(target, source)
            if target_dir.exists() and not any(target_dir.iterdir()):
                target_dir.rmdir()
            raise
        return manifest

    def list_trash(self) -> list[dict]:
        entries: list[dict] = []
        for directory in sorted(self.trash_root.iterdir()):
            if not directory.is_dir() or not self.PROJECT_ID_PATTERN.fullmatch(directory.name):
                continue
            manifest_path = directory / "manifest.json"
            project_path = directory / "project.json"
            if not manifest_path.exists() or not project_path.exists():
                continue
            try:
                entries.append(json.loads(manifest_path.read_text(encoding="utf-8")))
            except Exception as exc:
                raise RepositoryDataError(f"Trash entry {directory.name} cannot be validated") from exc
        return sorted(entries, key=lambda entry: entry.get("deleted_at", ""), reverse=True)

    def get_trashed(self, project_id: str) -> CreativeProject:
        """Load and validate one recoverable aggregate without restoring it."""

        self._project_path(project_id)
        project_path = self.trash_root / project_id / "project.json"
        if not project_path.exists():
            raise ProjectNotFoundError(project_id)
        try:
            project = self._decode(project_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RepositoryDataError(
                f"Trashed project {project_id} cannot be validated"
            ) from exc
        if project.id != project_id:
            raise RepositoryDataError(
                f"Trashed project {project_id} does not match its directory"
            )
        return project

    def restore(self, project_id: str) -> CreativeProject:
        target = self._project_path(project_id)
        if target.exists():
            raise FileExistsError(project_id)
        source = self.trash_root / project_id / "project.json"
        if not source.exists():
            raise ProjectNotFoundError(project_id)
        restored_dir = source.parent
        os.replace(source, target)
        try:
            project = self.get(project_id)
        except Exception:
            os.replace(target, source)
            raise
        for child in restored_dir.iterdir():
            child.unlink()
        restored_dir.rmdir()
        return project

    def purge(self, project_id: str) -> dict:
        """Remove a trash record after its caller has handled registered media."""
        target_dir = self.trash_root / project_id
        project_path = target_dir / "project.json"
        if not project_path.exists():
            raise ProjectNotFoundError(project_id)
        manifest_path = target_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"project_id": project_id}
        project_path.unlink()
        if manifest_path.exists():
            manifest_path.unlink()
        target_dir.rmdir()
        return manifest

    def purge_all_trash(self) -> list[dict]:
        """Remove every recoverable aggregate currently in the trash.

        Callers must decide whether any manifest is protected before invoking
        this method. Media files are intentionally not part of this operation;
        a project-record cleanup must never silently erase original material.
        """
        manifests = self.list_trash()
        return [self.purge(str(entry["project_id"])) for entry in manifests]

    def _project_path(self, project_id: str) -> Path:
        if not self.PROJECT_ID_PATTERN.fullmatch(project_id):
            raise InvalidProjectIdError(project_id)
        return self.root / f"{project_id}.json"

    @classmethod
    def _decode(cls, payload: str) -> CreativeProject:
        raw = json.loads(payload)
        version = raw.get("schema_version", 1)
        if version == 1:
            raw = cls._migrate_v1(raw)
        if raw.get("schema_version") == 2:
            raw = cls._migrate_v2(raw)
        if raw.get("schema_version") == 3:
            raw = cls._backfill_v3_contracts(raw)
            raw = cls._migrate_v3(raw)
        if raw.get("schema_version") == 4:
            raw = cls._migrate_v4(raw)
        if raw.get("schema_version") == 5:
            raw = cls._migrate_v5(raw)
        if raw.get("schema_version") == 6:
            raw = cls._migrate_v6(raw)
        if raw.get("schema_version") == 7:
            raw = cls._migrate_v7(raw)
        if raw.get("schema_version") == 8:
            raw = cls._migrate_v8(raw)
        if raw.get("schema_version") == 9:
            raw = cls._migrate_v9(raw)
        if raw.get("schema_version") == 10:
            raw = cls._migrate_v10(raw)
        if raw.get("schema_version") == 11:
            raw = cls._migrate_v11(raw)
        if raw.get("schema_version") == 12:
            raw = cls._migrate_v12(raw)
        if raw.get("schema_version") == 13:
            raw = cls._migrate_v13(raw)
        if raw.get("schema_version") == 14:
            raw = cls._migrate_v14(raw)
        if raw.get("schema_version") == 15:
            raw = cls._migrate_v15(raw)
        if raw.get("schema_version") == 16:
            raw = cls._migrate_v16(raw)
        if raw.get("schema_version") != 17:
            raise ValueError(f"Unsupported schema_version: {raw.get('schema_version')}")
        return CreativeProject.model_validate(raw)

    @staticmethod
    def _migrate_v16(raw: dict) -> dict:
        """Reserve display-only lyric translations without inventing text."""

        raw = deepcopy(raw)
        raw.setdefault("lyric_translations", [])
        raw["schema_version"] = 17
        return raw

    @staticmethod
    def _migrate_v15(raw: dict) -> dict:
        """Add auditable Suno lyrics slots without inventing sung-text evidence."""

        raw = deepcopy(raw)
        for job in raw.get("generation_jobs", []):
            lyrics_sha256 = None
            if (
                job.get("adapter") == "sunoapi_org"
                and job.get("vocal_status") == "required"
            ):
                prompt = job.get("request_payload", {}).get("prompt")
                if isinstance(prompt, str) and prompt.strip():
                    lyrics_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            job.setdefault("lyrics_sha256", lyrics_sha256)
        for take in raw.get("takes", []):
            take.setdefault("lyrics_fidelity", None)
        raw["schema_version"] = 16
        return raw

    @staticmethod
    def _migrate_v14(raw: dict) -> dict:
        """Add an empty audio-QC evidence slot without inventing measurements."""

        raw = deepcopy(raw)
        for take in raw.get("takes", []):
            take.setdefault("audio_qc", None)
        raw["schema_version"] = 15
        return raw

    @staticmethod
    def _migrate_v13(raw: dict) -> dict:
        """Reserve an explicit schema version for frozen user-plan revisions.

        No historical Run is rewritten: user_refinement is an append-only new
        lineage, and all older revision purposes retain their original shape.
        """

        raw = deepcopy(raw)
        raw["schema_version"] = 14
        return raw

    @staticmethod
    def _migrate_v12(raw: dict) -> dict:
        raw = deepcopy(raw)
        raw.setdefault("generation_batches", [])
        raw["schema_version"] = 13
        return raw

    @staticmethod
    def _migrate_v11(raw: dict) -> dict:
        """Add an empty pairwise-listening ledger without inventing preferences."""

        raw.setdefault("take_comparisons", [])
        raw["schema_version"] = 12
        return raw

    @staticmethod
    def _migrate_v10(raw: dict) -> dict:
        """Add only empty or legacy-labelled Phase 8B facts.

        Historical work-order, request, payload and authorization hashes are
        deliberately not recompiled.  A v10 job therefore remains executable
        only through its frozen compiler allow-list and is labelled
        ``LEGACY_HASH_ONLY`` rather than being upgraded to an intent snapshot it
        never possessed.
        """

        for run in raw.get("runs", []):
            seen_attempt_ids: set[str] = set()
            for attempt in run.get("stage_attempts", []):
                legacy_repair_id = attempt.get("repair_of_attempt_id")
                has_provable_predecessor = legacy_repair_id in seen_attempt_ids
                attempt.setdefault(
                    "attempt_kind",
                    "STRUCTURAL_REPAIR" if has_provable_predecessor else "LEGACY",
                )
                attempt.setdefault("initiated_by", "LEGACY")
                attempt.setdefault(
                    "predecessor_attempt_id",
                    legacy_repair_id if has_provable_predecessor else None,
                )
                attempt.setdefault("request_sha256", None)
                attempt.setdefault("request_prompt_sha256", None)
                attempt.setdefault("request_character_count", None)
                attempt.setdefault("budget_forecast", None)
                attempt.setdefault("budget_charge_requests", 0)
                attempt.setdefault("budget_charge_tokens", 0)
                attempt.setdefault("budget_charge_basis", "LEGACY")
                attempt.setdefault("backoff_ms", None)
                attempt.setdefault("recovery_contract_sha256", None)
                attempt.setdefault("failure_capsule", None)
                if attempt.get("id"):
                    seen_attempt_ids.add(attempt["id"])
            if run.get("error") is not None:
                run["error"].setdefault("budget_forecast", None)

        for job in raw.get("generation_jobs", []):
            # Schema v10 never persisted authoritative intent/projection snapshots.
            # Even if a malformed or downgraded fixture carries newer-looking
            # fields, treating them as v2 evidence would invent a contract that
            # did not exist at that schema boundary.
            job["projection_contract_status"] = "LEGACY_HASH_ONLY"
            job["input_brief_snapshot"] = None
            job["intent_snapshot"] = None
            job["projection_coverage_snapshot"] = None
            job["projection_loss_snapshot"] = None
            job["projection_coverage_sha256"] = None
            job["authorization_binding_version"] = "authorization-binding-v1"

        raw.setdefault("generation_reconciliations", [])
        raw["schema_version"] = 11
        return raw

    @staticmethod
    def _migrate_v9(raw: dict) -> dict:
        """Record the provider-payload fact hash without changing old authorization bindings."""

        for job in raw.get("generation_jobs", []):
            payload = job.get("request_payload")
            if not isinstance(payload, dict):
                raise ValueError("generation job request_payload must be an object")
            canonical = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            job["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
            job.setdefault("projection_route", None)
            job.setdefault("input_brief_sha256", None)
            job.setdefault("intent_sha256", None)
        raw["schema_version"] = 10
        return raw

    @staticmethod
    def _migrate_v8(raw: dict) -> dict:
        """Create legacy attempt receipts without inventing per-stage usage or provider receipts."""

        for run in raw.get("runs", []):
            run.setdefault("legacy_usage", dict(run.get("usage") or {}))
            run.setdefault("resume_count", 0)
            attempts = run.setdefault("stage_attempts", [])
            if attempts:
                continue
            run_status = run.get("status")
            run_error = run.get("error") or {}
            for sequence, step in enumerate(run.get("trace", []), start=1):
                stage_key = step.get("stage_key") or str(step.get("name", "stage")).lower().replace(
                    " ", "_"
                )
                status = step.get("status", "FAILED")
                if status == "NEEDS_REVIEW":
                    status = "SUCCEEDED"
                if status == "RUNNING" and run_status in {
                    "FAILED",
                    "INTERRUPTED",
                    "CANCELLED",
                }:
                    status = run_status
                elif status == "RUNNING":
                    status = "INTERRUPTED"
                error_matches = run_error.get("stage") == stage_key and status == "FAILED"
                attempts.append(
                    {
                        "id": str(
                            uuid5(
                                NAMESPACE_URL,
                                f"ai-music-director:v8-attempt:{run.get('id')}:{stage_key}:{sequence}",
                            )
                        ),
                        "run_id": run.get("id"),
                        "stage_key": stage_key,
                        "ordinal": 1,
                        "status": status,
                        "started_at": step.get("started_at")
                        or run.get("started_at")
                        or run.get("created_at"),
                        "response_received_at": None,
                        "completed_at": step.get("completed_at") or run.get("completed_at"),
                        "provider": run.get("engine", "legacy"),
                        "model": run.get("model"),
                        "provider_request_id": None,
                        "finish_reason": None,
                        "response_character_count": None,
                        "response_sha256": None,
                        "usage": {
                            "requests": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "total_tokens": 0,
                            "latency_ms": 0,
                            "estimated_cost_usd": None,
                        },
                        "usage_completeness": "LEGACY_INCOMPLETE",
                        "error_code": run_error.get("code") if error_matches else None,
                        "error_class": None,
                        "retryable": bool(run_error.get("retryable")) if error_matches else False,
                        "safe_message": run_error.get("message") if error_matches else None,
                        "repair_of_attempt_id": None,
                    }
                )
                if status in {"FAILED", "INTERRUPTED", "CANCELLED"}:
                    step["status"] = status
                    step["completed_at"] = step.get("completed_at") or run.get("completed_at")
                    step["output_summary"] = step.get("output_summary") or status.lower()
        raw["schema_version"] = 9
        return raw

    @staticmethod
    def _migrate_v7(raw: dict) -> dict:
        """Add optional MiniMax visual evidence without inventing old observations."""

        for asset in raw.get("source_assets", []):
            asset.setdefault("semantic_analysis", None)
        for run in raw.get("runs", []):
            for asset in run.get("source_asset_snapshot", []):
                asset.setdefault("semantic_analysis", None)
        for search_round in raw.get("search_rounds", []):
            for asset in search_round.get("source_asset_snapshot", []):
                asset.setdefault("semantic_analysis", None)
        raw["schema_version"] = 8
        return raw

    @staticmethod
    def _migrate_v6(raw: dict) -> dict:
        """Add source-asset lineage without claiming old runs observed attachments."""

        raw.setdefault("source_assets", [])
        for run in raw.get("runs", []):
            run.setdefault("source_asset_snapshot", [])
        for search_round in raw.get("search_rounds", []):
            search_round.setdefault("source_asset_snapshot", [])
        raw["schema_version"] = 7
        return raw

    @staticmethod
    def _migrate_v5(raw: dict) -> dict:
        """Add empty P0 collections without inventing search roles or audio claims."""

        raw.setdefault("search_rounds", [])
        raw.setdefault("audio_evidence", [])
        raw["schema_version"] = 6
        return raw

    @staticmethod
    def _migrate_v4(raw: dict) -> dict:
        project_source = raw["source"]
        for run in raw.get("runs", []):
            outputs = run.setdefault("outputs", {})
            source = CreateProjectRequest.model_validate(
                run.get("source_snapshot") or project_source
            )
            arrangement = [
                ArrangementSection.model_validate(section)
                for section in outputs.get("arrangement", [])
            ]
            outputs.setdefault(
                "duration_plan",
                build_generation_duration_plan(source, arrangement).model_dump(mode="json"),
            )
        for job in raw.get("generation_jobs", []):
            job.setdefault(
                "duration_mode",
                "validation_preview" if job.get("duration_ms") == 30_000 else "custom",
            )
        raw["schema_version"] = 5
        return raw

    @staticmethod
    def _migrate_v3(raw: dict) -> dict:
        raw.setdefault("generation_jobs", [])
        raw["schema_version"] = 4
        return raw

    @classmethod
    def _backfill_v3_contracts(cls, raw: dict) -> dict:
        """Backfill additive v3 fields without re-running a creative engine."""

        project_source = raw.get("source", {})
        for run in raw.get("runs", []):
            outputs = run.get("outputs", {})
            package = outputs.get("generation_package")
            if not isinstance(package, dict):
                continue
            source = run.get("source_snapshot") or project_source
            package.setdefault("vocal_status", cls._infer_vocal_status(source))
        return raw

    @staticmethod
    def _infer_vocal_status(source: dict) -> str:
        creation_mode = source.get("creation_mode", "undecided")
        vocals = source.get("vocals", "undecided")
        if creation_mode == "vocal_song" or vocals == "vocal":
            return "required"
        if creation_mode == "instrumental_music" or vocals == "instrumental":
            return "forbidden"
        return "undecided"

    @classmethod
    def _migrate_v2(cls, raw: dict) -> dict:
        source = raw.setdefault("source", {})
        source.setdefault("creation_mode", cls._infer_creation_mode(source))
        source.setdefault("lyrics_language", "跟随创作描述")
        source.setdefault("vocal_preference", "agent_decides")
        for run in raw.get("runs", []):
            outputs = run.setdefault("outputs", {})
            outputs.setdefault("song_plan", None)
            outputs.setdefault("vocal_design", None)
            package = outputs.get("generation_package")
            if isinstance(package, dict):
                package.setdefault("lyric_content", None)
            run.setdefault("planned_stages", [step.get("name", "") for step in run.get("trace", []) if step.get("name")])
            run.setdefault("source_snapshot", source)
            run.setdefault("workflow_version", "legacy-fixed-workflow-v1")
            for step in run.get("trace", []):
                step.setdefault("stage_key", None)
        raw["schema_version"] = 3
        return raw

    @staticmethod
    def _infer_creation_mode(source: dict) -> str:
        vocals = str(source.get("vocals", "undecided")).lower()
        text = " ".join(
            [
                str(source.get("intent", "")),
                str(source.get("inspiration", "")),
                *[str(item) for item in source.get("keywords", [])],
            ]
        ).lower()
        if vocals == "vocal":
            return "vocal_song"
        if any(term in text for term in ("游戏", "game", "关卡", "战斗音乐")):
            return "game_score"
        if any(term in text for term in ("短片", "影视", "电影", "配乐", "screen", "film", "soundtrack")):
            return "screen_score"
        if any(term in text for term in ("冥想", "助眠", "专注", "疗愈", "functional", "meditation", "sleep")):
            return "functional_music"
        if any(term in text for term in ("改编", "重编", "remix", "rearrange")):
            return "remix_arrangement"
        if any(term in text for term in ("实验声音", "声音艺术", "electroacoustic", "sound art")):
            return "experimental_sound"
        if any(term in text for term in ("纯音乐", "器乐", "instrumental")):
            return "instrumental_music"
        return "undecided"

    @staticmethod
    def _migrate_v1(raw: dict) -> dict:
        project_id = raw["id"]
        run_id = str(uuid5(NAMESPACE_URL, f"ai-music-director:v1:{project_id}"))
        created_at = raw.get("created_at") or datetime.now(timezone.utc).isoformat()
        updated_at = raw.get("updated_at") or created_at
        dna = raw["music_dna"]
        sound_plan = {
            "foreground": ["legacy project: foreground role not recorded"],
            "midground": list(dna.get("instrumentation", []))[:3] or ["legacy instrumentation"],
            "background": list(dna.get("texture", []))[:3] or ["legacy texture"],
            "spatial_strategy": dna.get("mix_perspective", "legacy project: spatial strategy not recorded"),
            "dynamic_strategy": dna.get("dynamic_arc", "legacy project: dynamic strategy not recorded"),
            "mix_notes": ["Migrated from schema v1; review before generation."],
            "avoid": ["Do not treat migrated defaults as an observed preference."],
        }
        old_status = raw.get("status", "READY_FOR_REVIEW")
        project_status = (
            old_status
            if old_status in {"DRAFT", "READY_FOR_REVIEW", "APPROVED_FOR_GENERATION", "ARCHIVED"}
            else "READY_FOR_REVIEW"
        )
        return {
            "schema_version": 2,
            "id": project_id,
            "revision": raw.get("revision", 1),
            "status": project_status,
            "generation_status": raw.get("generation_status", "NOT_CONNECTED"),
            "created_at": created_at,
            "updated_at": updated_at,
            "source": raw["source"],
            "runs": [
                {
                    "id": run_id,
                    "project_id": project_id,
                    "source_revision": raw.get("revision", 1),
                    "engine": "heuristic",
                    "engine_version": "heuristic-v1-migrated",
                    "model": None,
                    "status": "SUCCEEDED",
                    "current_stage": "human_review",
                    "outputs": {
                        "creative_brief": raw["creative_brief"],
                        "emotion_profile": raw["emotion_profile"],
                        "music_dna": dna,
                        "arrangement": raw.get("arrangement", []),
                        "sound_plan": sound_plan,
                        "generation_package": raw["generation_package"],
                        "critique": raw["critique"],
                    },
                    "trace": raw.get("trace", []),
                    "usage": {
                        "requests": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "latency_ms": 0,
                        "estimated_cost_usd": None,
                    },
                    "error": None,
                    "created_at": created_at,
                    "started_at": created_at,
                    "completed_at": updated_at,
                }
            ],
            "selected_run_id": run_id,
            "takes": [],
            "taste_evidence": [],
        }
