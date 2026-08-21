import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { expect, test } from "@playwright/test";

const PROJECT_ID = "m1-ui-project";
const TAKE_ID = "take-m1-ui";
const frontendRoot = path.resolve(__dirname, "..");
const repositoryRoot = path.resolve(frontendRoot, "../..");

const FIXTURE_SCRIPT = String.raw`
import asyncio
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.backend.music_director.models import (
    CreateProjectRequest,
    GenerationTake,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService

with tempfile.TemporaryDirectory(prefix="amd-m1-ui-") as temporary_directory:
    repository = JsonProjectRepository(Path(temporary_directory) / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(
        CreateProjectRequest(
            title="暮色信号",
            inspiration="雨停以后，城市边缘出现一束迟到但温暖的信号",
            creation_mode="instrumental_music",
            intent="克制而有希望的短片配乐",
            keywords=["克制", "温暖"],
            target_duration_seconds=90,
            vocals="instrumental",
        )
    )
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, queued.id))
    service.select_run(
        project.id,
        SelectRunRequest(run_id=completed.id, reason="结构清楚，情绪转折准确"),
    )
    latest = service.get_project(project.id)
    latest.takes.append(
        GenerationTake(
            id="take-m1-ui",
            project_id=project.id,
            run_id=completed.id,
            filename="暮色信号-v1.wav",
            relative_path="mock/暮色信号-v1.wav",
            sha256="a" * 64,
            mime_type="audio/wav",
            size_bytes=16044,
            duration_seconds=90,
            provider="M1 UI 隔离夹具",
            codec="pcm_s16le",
            sample_rate_hz=48000,
            channels=2,
            bitrate_bps=1536000,
            imported_at=datetime.now(timezone.utc),
        )
    )
    latest.generation_status = "VERIFIED"
    latest.id = "m1-ui-project"
    print(latest.model_dump_json())
`;

type JsonObject = Record<string, unknown>;

let cachedProject: JsonObject | null = null;

function isolatedProject(): JsonObject {
  if (cachedProject) return cachedProject;
  const python = [
    process.env.PYTHON_BIN,
    path.join(repositoryRoot, ".venv", "bin", "python"),
    "/opt/homebrew/bin/python3.12",
    "/usr/local/bin/python3.12",
  ].find((candidate): candidate is string => Boolean(candidate && existsSync(candidate)));
  if (!python) {
    throw new Error("M1 UI fixture requires Python 3.11+ with the project dependencies. Set PYTHON_BIN to the isolated project interpreter.");
  }
  const result = execFileSync(python, ["-c", FIXTURE_SCRIPT], {
    cwd: repositoryRoot,
    encoding: "utf8",
    env: {
      NODE_ENV: "test",
      PATH: process.env.PATH,
      PYTHONPATH: repositoryRoot,
      PYTHONNOUSERSITE: "1",
      LANG: process.env.LANG ?? "en_US.UTF-8",
    },
  });
  cachedProject = JSON.parse(result) as JsonObject;
  return cachedProject;
}

function silentWav(seconds = 1): Buffer {
  const sampleRate = 8_000;
  const samples = sampleRate * seconds;
  const dataSize = samples * 2;
  const wav = Buffer.alloc(44 + dataSize);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + dataSize, 4);
  wav.write("WAVE", 8);
  wav.write("fmt ", 12);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24);
  wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(dataSize, 40);
  return wav;
}

type IsolatedApiOptions = {
  project?: JsonObject;
  resumeBodies?: JsonObject[];
};

async function installIsolatedApi(page: Page, options: IsolatedApiOptions = {}) {
  const mutationRequests: string[] = [];
  const unknownRequests: string[] = [];
  const project = options.project ?? isolatedProject();
  const selectedRunId = String(project.selected_run_id);
  const selectedRun = (project.runs as JsonObject[]).find((run) => run.id === selectedRunId)!;
  const creativeContractSha256 = String(selectedRun.creative_contract_sha256);

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const method = request.method();
    const pathname = new URL(request.url()).pathname;

    if (method === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/generation/preview`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          version: "autonomous-generation-preview-v1",
          project_id: PROJECT_ID,
          run_id: selectedRunId,
          creative_contract_sha256: creativeContractSha256,
          route_decision: {
            version: "generation-route-v2",
            adapter: "minimax_music",
            provider: "minimax",
            model_id: "music-3.0",
            reason: "隔离 UI 夹具的本地路线。",
            capability_match: [],
            alternatives_considered: [],
            evidence_version: null,
            candidate_evidence: [],
            search_advisories: [],
            compiler_version: "minimax-music-v1",
            created_at: new Date().toISOString(),
            decision_sha256: "8".repeat(64),
          },
          quote: {
            billing_mode: "token_plan_quota",
            rate_usd_per_minute: null,
            pricing_observed_at: new Date().toISOString(),
            pricing_source_url: "https://example.invalid/minimax",
            estimated_cost_usd: null,
            max_cost_usd: null,
            max_generation_requests: 1,
            max_paid_outputs: null,
            expires_at: new Date(Date.now() + 60_000).toISOString(),
          },
          payload_sha256: "9".repeat(64),
          max_paid_outputs: null,
          external_requests: 0,
          repository_writes: 0,
        }),
      });
      return;
    }

    const generationResume = pathname.match(new RegExp(`^/api/amd/projects/${PROJECT_ID}/generation/batches/([^/]+)/resume$`));
    if (method === "POST" && generationResume && options.resumeBodies) {
      mutationRequests.push(`${method} ${pathname}`);
      options.resumeBodies.push(request.postDataJSON() as JsonObject);
      const batch = (project.generation_batches as JsonObject[] | undefined)?.find((item) => item.id === generationResume[1]);
      await route.fulfill({
        status: 202,
        contentType: "application/json",
        body: JSON.stringify(batch ?? {}),
      });
      return;
    }

    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
      mutationRequests.push(`${method} ${pathname}`);
      await route.fulfill({
        status: 409,
        contentType: "application/json",
        body: JSON.stringify({ detail: "M1 UI tests forbid mutations" }),
      });
      return;
    }

    if (pathname === "/api/amd/health") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "READY",
          components: {
            repository: "READY",
            agent_provider: "DEEPSEEK",
            agent_runtime: "CONFIGURED_UNVERIFIED",
            generation_adapter: "ELEVEN_MUSIC_AVAILABLE",
          },
        }),
      });
      return;
    }

    if (pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }

    if (pathname === `/api/amd/projects/${PROJECT_ID}`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(project),
      });
      return;
    }

    if (pathname === `/api/amd/runs/${selectedRunId}/recovery`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          version: "run-recovery-v1",
          project_id: PROJECT_ID,
          run_id: selectedRunId,
          status: "SUCCEEDED",
          category: "ready_to_listen",
          primary_action: "listen",
          can_resume: false,
          can_create_corrective_revision: true,
          summary: "当前选定方向已有可试听成品，下一步是试听并评价。",
          effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。",
          quality_review: null,
          credential_reads: 0,
          repository_writes: 0,
          external_requests: 0,
        }),
      });
      return;
    }

    if (pathname === `/api/amd/projects/${PROJECT_ID}/media-health`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "READY",
          project_id: PROJECT_ID,
          checked_at: new Date().toISOString(),
          checksum_verification: "FULL",
          entries: [
            {
              project_id: PROJECT_ID,
              asset_id: TAKE_ID,
              asset_type: "take",
              filename: "暮色信号-v1.wav",
              status: "READY",
              reason: "registered physical file is present and verified",
              expected_size_bytes: 16044,
              observed_size_bytes: 16044,
              checksum_verified: true,
            },
          ],
          ready_count: 1,
          degraded_count: 0,
        }),
      });
      return;
    }

    if (pathname === "/api/amd/providers") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify([
          {
            provider: "eleven_music",
            configured: false,
            runtime_status: "CREDENTIAL_MISSING",
            model: "music_v2",
            base_url: "https://api.elevenlabs.io",
            storage: "macos_keychain",
            last_verified_at: null,
            subscription_tier: null,
            subscription_status: null,
            verification_boundary: null,
          },
          {
            provider: "minimax_music",
            configured: false,
            runtime_status: "CREDENTIAL_MISSING",
            model: "music-3.0",
            base_url: "https://api.minimaxi.com",
            storage: "macos_keychain",
            last_verified_at: null,
            subscription_tier: null,
            subscription_status: null,
            verification_boundary: null,
          },
        ]),
      });
      return;
    }

    if (pathname === `/api/amd/takes/${TAKE_ID}/audio`) {
      await route.fulfill({ status: 200, contentType: "audio/wav", body: silentWav() });
      return;
    }

    unknownRequests.push(`${method} ${pathname}`);
    await route.fulfill({
      status: 501,
      contentType: "application/json",
      body: JSON.stringify({ detail: `No isolated fixture for ${method} ${pathname}` }),
    });
  });

  return { mutationRequests, unknownRequests };
}

function generationBatchRecoveryProject(includeUnknown: boolean): JsonObject {
  const project = structuredClone(isolatedProject());
  const runId = String(project.selected_run_id);
  const createdAt = "2026-08-19T02:00:00Z";
  const unknownJob = {
    id: "generation-unknown-minimax",
    project_id: PROJECT_ID,
    run_id: runId,
    status: "UNKNOWN_SUBMISSION",
    adapter: "minimax_music",
    provider: "minimax",
    model_id: "music-3.0",
    take_id: null,
    take_ids: [],
    provider_song_id: null,
    submitted_at: createdAt,
    error: null,
  };
  const pendingJobs = [
    {
      id: "generation-pending-mureka",
      project_id: PROJECT_ID,
      run_id: runId,
      status: "AWAITING_AUTHORIZATION",
      adapter: "mureka_music",
      provider: "mureka",
      model_id: "music-2.6",
      take_id: null,
      take_ids: [],
      provider_song_id: null,
      submitted_at: null,
      error: null,
    },
    {
      id: "generation-pending-suno",
      project_id: PROJECT_ID,
      run_id: runId,
      status: "AWAITING_AUTHORIZATION",
      adapter: "sunoapi_org",
      provider: "sunoapi_org",
      model_id: "V5",
      take_id: null,
      take_ids: [],
      provider_song_id: null,
      submitted_at: null,
      error: null,
    },
  ];
  const jobs = includeUnknown ? [unknownJob, ...pendingJobs] : pendingJobs;
  const routeFor = (job: JsonObject, maxPaidOutputs: number) => ({
    adapter: job.adapter,
    provider: job.provider,
    model_id: job.model_id,
    job_id: job.id,
    payload_sha256: "c".repeat(64),
    route_decision_sha256: "d".repeat(64),
    max_paid_outputs: maxPaidOutputs,
  });
  const routes = includeUnknown
    ? [routeFor(unknownJob, 1), ...pendingJobs.map((job) => routeFor(job, 2))]
    : pendingJobs.map((job) => routeFor(job, 2));
  const batch = {
    version: "generation-batch-v1",
    id: includeUnknown ? "batch-unknown-and-pending" : "batch-pending-only",
    project_id: PROJECT_ID,
    run_id: runId,
    mode: "selected_providers",
    requested_adapter: null,
    requested_adapters: routes.map((route) => route.adapter),
    creative_contract_sha256: "a".repeat(64),
    batch_preview_sha256: "b".repeat(64),
    routes,
    job_ids: jobs.map((job) => job.id),
    total_generation_requests: jobs.length,
    total_paid_outputs: routes.reduce((total, route) => total + route.max_paid_outputs, 0),
    status: "PAUSED",
    pause_code: includeUnknown ? "GENERATION_BATCH_UNKNOWN_SUBMISSION" : "GENERATION_BATCH_PENDING",
    pause_message: includeUnknown ? "一个平台任务的结果未知；其他任务尚未开始。" : "还有两个任务尚未开始。",
    selected_take_id: null,
    selection_reason: null,
    selected_at: null,
    created_at: createdAt,
    updated_at: createdAt,
  };
  project.generation_jobs = jobs;
  project.generation_batches = [batch];
  return project;
}

function qualityGuardProject(): JsonObject {
  const project = structuredClone(isolatedProject());
  const runs = project.runs as JsonObject[];
  const run = runs.at(-1)!;
  project.selected_run_id = null;
  project.takes = [];
  run.status = "NEEDS_REVIEW";
  run.current_stage = "quality_guard";
  run.revision_number = 4;
  run.completed_at = new Date().toISOString();
  run.error = {
    code: "LYRICS_CONTRACT_MISMATCH",
    stage: "quality_guard",
    message: "歌词来源和交接内容不一致",
    retryable: false,
  };
  return project;
}

async function installQualityRecoveryApi(
  page: Page,
  options: { recoveryError?: boolean; preflightError?: boolean; activeChild?: boolean } = {},
) {
  const project = qualityGuardProject();
  const run = (project.runs as JsonObject[]).at(-1)!;
  const runId = String(run.id);
  const preflightRequests: JsonObject[] = [];
  const revisionRequests: JsonObject[] = [];
  const unknownRequests: string[] = [];
  const qualityReview = {
    version: "run-quality-review-v1",
    project_id: PROJECT_ID,
    run_id: runId,
    scope: "lyrics",
    issue_codes: ["USER_LYRIC_LINES_MISSING", "LYRICS_ORIGIN_MISMATCH", "GENERATION_PACKAGE_LYRICS_MISMATCH"],
    user_lyric_line_count: 28,
    song_plan_lyric_line_count: 34,
    generation_package_lyric_line_count: 28,
    missing_user_lyric_lines: ["孤舟已过万重山", "回首不见旧长安", "杯中月落霜华冷", "此去江湖各自安"],
    additional_song_plan_lyric_lines: ["风又起", "灯未熄", "不问归期", "不问归期", "再唱一程", "再唱一程", "故人远", "长夜短", "策马去", "莫回看"],
    song_plan_lyrics_origin: "user_provided",
    expected_origin: "mixed",
    package_matches_user_lyrics: true,
    package_matches_song_plan: false,
    summary: "Song Plan 漏掉 4 行用户原词，并包含 10 个额外行次；Generation Package 与 Song Plan 不一致。",
    recommended_instruction: "完整保留用户提供的 28 行原歌词并保持相对顺序；额外原创或重复行次可按结构需要保留、改写或删除，来源标记与实际内容一致，并让 Song Plan 与 Generation Package 使用同一份歌词。",
    credential_reads: 0,
    repository_writes: 0,
    external_requests: 0,
  };
  const recovery = {
    version: "run-recovery-v1",
    project_id: PROJECT_ID,
    run_id: runId,
    status: "NEEDS_REVIEW",
    category: "quality_review",
    primary_action: "create_corrective_revision",
    can_resume: false,
    can_create_corrective_revision: true,
    summary: "方向产物已保留，但确定性质检发现冲突；可建立一个追加式纠偏版本。",
    effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。",
    quality_review: qualityReview,
    credential_reads: 0,
    repository_writes: 0,
    external_requests: 0,
  };
  const activeChild = options.activeChild ? {
    ...structuredClone(run),
    id: "quality-corrective-child",
    parent_run_id: runId,
    revision_number: 5,
    run_purpose: "critic_refinement",
    status: "RUNNING",
    current_stage: "composer",
    error: null,
    created_at: new Date(Date.parse(String(run.created_at)) + 60_000).toISOString(),
    started_at: new Date().toISOString(),
    completed_at: null,
  } as JsonObject : null;
  if (activeChild) {
    (project.runs as JsonObject[]).push(activeChild);
    Object.assign(recovery, {
      primary_action: "wait",
      can_create_corrective_revision: false,
      active_child_run_id: activeChild.id,
      summary: "纠错版本已经创建并正在运行，请查看活动子版本。",
    });
  }
  const preflight = {
    version: "direction-run-preflight-v1",
    preflight_id: "q".repeat(64),
    project_id: PROJECT_ID,
    source_revision: run.source_revision,
    run_purpose: "critic_refinement",
    parent_run_id: runId,
    active_source_ids: [],
    engine: "deepseek",
    engine_version: "deepseek-chat-completions-v4",
    model: "deepseek-v4-flash",
    runtime_status: "TEST_READY",
    execution_available: true,
    task_graph: run.task_graph,
    planned_stages: run.planned_stages,
    work_order: run.work_order,
    work_order_sha256: "w".repeat(64),
    budget_policy: run.budget_policy,
    compiled_at: new Date().toISOString(),
    expires_at: new Date(Date.now() + 15 * 60_000).toISOString(),
    effect_boundary: "零外部调用纠错预检；尚未创建 Run，也没有调用音乐生成 Provider。",
  };

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const method = request.method();
    const pathname = new URL(request.url()).pathname;
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/runs/${runId}/recovery`) {
      await route.fulfill(options.recoveryError
        ? { status: 503, contentType: "application/json", body: JSON.stringify({ detail: { reason: "恢复合同暂时不可用" } }) }
        : { status: 200, contentType: "application/json", body: JSON.stringify(recovery) });
      return;
    }
    if (activeChild && method === "GET" && pathname === `/api/amd/runs/${String(activeChild.id)}/recovery`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          version: "run-recovery-v1",
          project_id: PROJECT_ID,
          run_id: activeChild.id,
          status: "RUNNING",
          category: "active",
          primary_action: "wait",
          can_resume: false,
          can_create_corrective_revision: false,
          active_child_run_id: null,
          summary: "纠错版本正在运行。",
          effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。",
          quality_review: null,
          credential_reads: 0,
          repository_writes: 0,
          external_requests: 0,
        }),
      });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}/media-health`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ status: "READY", project_id: PROJECT_ID, checked_at: new Date().toISOString(), checksum_verification: "FULL", entries: [], ready_count: 0, degraded_count: 0 }),
      });
      return;
    }
    if (method === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/runs/${runId}/revisions/preflight`) {
      preflightRequests.push(request.postDataJSON() as JsonObject);
      await route.fulfill(options.preflightError
        ? { status: 409, contentType: "application/json", body: JSON.stringify({ detail: { reason: "纠错预检已失效，请重新读取恢复合同" } }) }
        : { status: 200, contentType: "application/json", body: JSON.stringify(preflight) });
      return;
    }
    if (method === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/runs/${runId}/revisions`) {
      revisionRequests.push(request.postDataJSON() as JsonObject);
      await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "UI contract test forbids revision execution" }) });
      return;
    }
    unknownRequests.push(`${method} ${pathname}`);
    await route.fulfill({ status: 501, contentType: "application/json", body: JSON.stringify({ detail: `No quality fixture for ${method} ${pathname}` }) });
  });

  return { project, runId, activeChildId: activeChild ? String(activeChild.id) : null, qualityReview, preflightRequests, revisionRequests, unknownRequests };
}

async function installStoppedRecoveryApi(page: Page, fixture: {
  status: "FAILED" | "INTERRUPTED" | "CANCELLED";
  category: "resumable_failure" | "terminal_failure" | "cancelled";
  primaryAction: "resume" | "start_new_run";
  canResume: boolean;
}, options: { mutationResult?: "success" | "error" | "forbid" } = {}) {
  const project = qualityGuardProject();
  const run = (project.runs as JsonObject[]).at(-1)!;
  const runId = String(run.id);
  run.status = fixture.status;
  run.current_stage = fixture.status === "CANCELLED" ? "cancelled" : "composer";
  run.error = fixture.status === "CANCELLED" ? null : {
    code: fixture.canResume ? "AGENT_STAGE_FAILED" : "RUN_RECOVERY_EXHAUSTED",
    stage: "composer",
    message: fixture.canResume ? "阶段未完成但允许断点继续" : "当前 Run 已超过安全续跑边界",
    retryable: fixture.canResume,
  };
  const mutationRequests: string[] = [];
  const counters = { projectGets: 0 };
  const recovery = {
    version: "run-recovery-v1",
    project_id: PROJECT_ID,
    run_id: runId,
    status: fixture.status,
    category: fixture.category,
    primary_action: fixture.primaryAction,
    can_resume: fixture.canResume,
    can_create_corrective_revision: false,
    summary: fixture.canResume ? "任务仍在既有断点续跑边界内。" : "当前 Run 不再满足续跑边界，请建立新方向任务。",
    effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。",
    quality_review: null,
    credential_reads: 0,
    repository_writes: 0,
    external_requests: 0,
  };
  const preflight = {
    version: "direction-run-preflight-v1",
    preflight_id: "n".repeat(64),
    project_id: PROJECT_ID,
    source_revision: run.source_revision,
    run_purpose: "direction",
    parent_run_id: null,
    active_source_ids: [],
    engine: "deepseek",
    engine_version: "deepseek-chat-completions-v4",
    model: "deepseek-v4-flash",
    runtime_status: "TEST_READY",
    execution_available: true,
    task_graph: run.task_graph,
    planned_stages: run.planned_stages,
    work_order: run.work_order,
    work_order_sha256: "s".repeat(64),
    budget_policy: run.budget_policy,
    compiled_at: new Date().toISOString(),
    expires_at: new Date(Date.now() + 15 * 60_000).toISOString(),
    effect_boundary: "零调用新方案预检；尚未创建 Run。",
  };
  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const method = request.method();
    const pathname = new URL(request.url()).pathname;
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}`) {
      counters.projectGets += 1;
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/runs/${runId}/recovery`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(recovery) });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}/media-health`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "READY", project_id: PROJECT_ID, checked_at: new Date().toISOString(), checksum_verification: "FULL", entries: [], ready_count: 0, degraded_count: 0 }) });
      return;
    }
    if (method === "POST" && pathname === `/api/amd/runs/${runId}/resume`) {
      mutationRequests.push(`${method} ${pathname}`);
      if (options.mutationResult === "success") {
        run.status = "RUNNING";
        run.current_stage = "resuming";
        run.error = null;
        Object.assign(recovery, {
          status: "RUNNING",
          category: "active",
          primary_action: "wait",
          can_resume: false,
          summary: "恢复请求已接受，正在从失败阶段继续。",
        });
        await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify(run) });
      } else {
        await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: { reason: options.mutationResult === "error" ? "续跑锁已变化，请重新读取恢复方式" : "Stopped-state UI test forbids mutations" } }) });
      }
      return;
    }
    if (method === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/runs`) {
      mutationRequests.push(`${method} ${pathname}`);
      if (options.mutationResult === "success") {
        run.status = "RUNNING";
        run.current_stage = "intake";
        run.error = null;
        await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify(run) });
      } else {
        await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "新方案启动失败" }) });
      }
      return;
    }
    if (method === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/runs/preflight`) {
      mutationRequests.push(`${method} ${pathname}`);
      await route.fulfill(options.mutationResult === "success"
        ? { status: 200, contentType: "application/json", body: JSON.stringify(preflight) }
        : { status: 409, contentType: "application/json", body: JSON.stringify({ detail: { reason: options.mutationResult === "error" ? "新方案预检失败，请重新确认项目版本" : "Stopped-state UI test forbids mutations" } }) });
      return;
    }
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) mutationRequests.push(`${method} ${pathname}`);
    await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "Stopped-state UI test forbids mutations" }) });
  });
  return { mutationRequests, counters, runId };
}

async function installNewerBlockedProjectApi(page: Page) {
  const project = structuredClone(isolatedProject());
  const selectedRunId = String(project.selected_run_id);
  const selected = (project.runs as JsonObject[]).find((run) => run.id === selectedRunId)!;
  const blocked = {
    ...structuredClone(selected),
    id: "newer-blocked-run",
    revision_number: 2,
    status: "FAILED",
    current_stage: "composer",
    error: { code: "RUN_RECOVERY_EXHAUSTED", stage: "composer", message: "安全续跑次数已用尽", retryable: false },
    created_at: new Date(Date.parse(String(selected.created_at)) + 60_000).toISOString(),
    completed_at: new Date().toISOString(),
  } as JsonObject;
  (project.runs as JsonObject[]).push(blocked);
  const mutationRequests: string[] = [];
  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const method = request.method();
    const pathname = new URL(request.url()).pathname;
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/runs/${String(blocked.id)}/recovery`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ version: "run-recovery-v1", project_id: PROJECT_ID, run_id: blocked.id, status: "FAILED", category: "terminal_failure", primary_action: "start_new_run", can_resume: false, can_create_corrective_revision: false, active_child_run_id: null, summary: "最新方案需要处理，当前 Run 不可续跑。", effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。", quality_review: null, credential_reads: 0, repository_writes: 0, external_requests: 0 }) });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/runs/${selectedRunId}/recovery`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ version: "run-recovery-v1", project_id: PROJECT_ID, run_id: selectedRunId, status: "SUCCEEDED", category: "ready_to_listen", primary_action: "listen", can_resume: false, can_create_corrective_revision: true, active_child_run_id: null, summary: "已选成功版仍可试听。", effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。", quality_review: null, credential_reads: 0, repository_writes: 0, external_requests: 0 }) });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}/media-health`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "READY", project_id: PROJECT_ID, checked_at: new Date().toISOString(), checksum_verification: "FULL", entries: [], ready_count: 0, degraded_count: 0 }) });
      return;
    }
    if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/takes/${TAKE_ID}/audio`) {
      await route.fulfill({ status: 200, contentType: "audio/wav", body: silentWav() });
      return;
    }
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) mutationRequests.push(`${method} ${pathname}`);
    await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "Newer-blocked UI test forbids mutations" }) });
  });
  return { selectedRunId, blockedRunId: String(blocked.id), mutationRequests };
}

const LYRICS_JOB_ID = "generation-job-lyrics-ui";

function deviatedLyricsReport(): JsonObject {
  return {
    version: "suno-lyrics-fidelity-v1",
    status: "DEVIATED",
    provider: "sunoapi_org",
    provider_task_id: "suno-task-lyrics-ui",
    provider_audio_id: "suno-audio-lyrics-ui",
    requested_lyrics_sha256: "1".repeat(64),
    provider_prompt_sha256: "2".repeat(64),
    provider_prompt_matches_request: false,
    requested_line_count: 4,
    actual_segment_count: 3,
    ordered_match_count: 2,
    ordered_coverage_ratio: 0.5,
    missing_occurrence_count: 2,
    extra_occurrence_count: 1,
    reordered_occurrence_count: 1,
    actual_segments: [
      { text: "逆光而行", start_seconds: 4.8, end_seconds: 8.2, alignment_succeeded: true },
      { text: "直到天明", start_seconds: 12.1, end_seconds: 15.6, alignment_succeeded: true },
      { text: "逆光而行", start_seconds: 19.4, end_seconds: 22.7, alignment_succeeded: false },
    ],
    provider_alignment_value: 0.72,
    provider_response_sha256: "3".repeat(64),
    issues: ["MISSING_OCCURRENCES", "EXTRA_OCCURRENCES", "REORDERED_OCCURRENCES"],
    checked_at: new Date().toISOString(),
    evidence_boundary: "Only provider-returned timestamped lyrics were compared; no acoustic transcription was inferred.",
  };
}

function lyricsFidelityProject(
  adapter: "sunoapi_org" | "eleven_music",
  fidelity: JsonObject | null,
): JsonObject {
  const isSuno = adapter === "sunoapi_org";
  const createdAt = "2026-08-15T06:00:00Z";
  const selectedRunId = "lyrics-ui-run";
  const source = {
    title: "暮色信号",
    inspiration: "雨停以后，城市边缘出现一束迟到但温暖的信号",
    creation_mode: "vocal_song",
    intent: "克制而有希望的中文人声作品",
    keywords: ["克制", "温暖"],
    style_tags: ["独立流行"],
    target_duration_seconds: 90,
    vocals: "vocal",
    lyrics_language: "中文",
    lyrics_seed: "逆光而行\n别再回头\n穿过长夜\n直到天明",
    lyrics_fidelity: "preserve_exact",
    vocal_preference: "agent_decides",
    vocal_direction: null,
    reference_notes: null,
  };
  const run = {
    id: selectedRunId,
    project_id: PROJECT_ID,
    source_revision: 1,
    run_purpose: "direction",
    parent_run_id: null,
    revision_number: 1,
    revision_basis: null,
    engine: "deepseek",
    engine_version: "deepseek-agent-engine-v1",
    workflow_version: "music-director-v1",
    model: "deepseek-v4-flash",
    status: "SUCCEEDED",
    current_stage: "human_review",
    planned_stages: [],
    task_graph: [],
    work_order: null,
    work_order_sha256: null,
    creative_contract: null,
    creative_contract_sha256: "a".repeat(64),
    budget_policy: null,
    source_snapshot: source,
    source_asset_snapshot: [],
    outputs: {
      creative_brief: { theme: "穿过长夜，仍然保留一点暖光", narrative: "从克制走向微弱释放。" },
      emotion_profile: null,
      music_dna: null,
      song_plan: {
        working_title: "暮色信号",
        core_hook: "逆光而行",
        melodic_strategy: "克制主歌进入开放副歌",
        lyrics_origin: "user_provided",
        sections: [
          { name: "主歌", section_type: "vocal", lyrics: ["逆光而行", "别再回头"] },
          { name: "副歌", section_type: "vocal", lyrics: ["穿过长夜", "直到天明"] },
        ],
      },
      arrangement: [],
      vocal_design: { character: "克制、清晰的中文主唱" },
      sound_plan: null,
      generation_package: {
        adapter_mode: "provider_api",
        generation_status: "READY",
        vocal_status: "required",
        prompt_zh: "克制而温暖的中文独立流行",
        prompt_en: "restrained warm Chinese indie pop",
        negative_guidance: ["不要过度堆叠"],
        structural_notes: [],
        lyric_direction: "逐行保留提交歌词",
        lyric_content: source.lyrics_seed,
        provenance_note: "隔离歌词状态 UI 夹具",
      },
      duration_plan: null,
      critique: null,
    },
    trace: [],
    stage_attempts: [],
    legacy_usage: { requests: 0, input_tokens: 0, output_tokens: 0, total_tokens: 0, latency_ms: 0, estimated_cost_usd: null },
    usage: { requests: 0, input_tokens: 0, output_tokens: 0, total_tokens: 0, latency_ms: 0, estimated_cost_usd: null },
    resume_count: 0,
    error: null,
    created_at: createdAt,
    started_at: createdAt,
    completed_at: createdAt,
  };
  const take = {
    id: TAKE_ID,
    project_id: PROJECT_ID,
    run_id: selectedRunId,
    filename: isSuno ? "暮色信号-suno.mp3" : "暮色信号-eleven.mp3",
    relative_path: "mock/lyrics-ui.mp3",
    sha256: "b".repeat(64),
    mime_type: "audio/mpeg",
    size_bytes: 16_044,
    duration_seconds: 90,
    provider: isSuno ? "sunoapi_org" : "elevenlabs",
    provider_job_id: isSuno ? "suno-task-lyrics-ui" : "eleven-task-lyrics-ui",
    origin: "generated_api",
    generation_job_id: LYRICS_JOB_ID,
    adapter,
    model_id: isSuno ? "V5" : "music_v2",
    output_format: isSuno ? "mp3" : "mp3_48000_192",
    request_sha256: "4".repeat(64),
    codec: "mp3",
    sample_rate_hz: 48_000,
    channels: 2,
    bitrate_bps: 192_000,
    audio_qc: null,
    lyrics_fidelity: fidelity,
    deterministic_audio_analysis: null,
    quality_assessment: null,
    imported_at: createdAt,
    evaluation: null,
  };
  const project: JsonObject = {
    schema_version: 15,
    id: PROJECT_ID,
    revision: 1,
    status: "DRAFT",
    generation_status: "VERIFIED",
    created_at: createdAt,
    updated_at: createdAt,
    source,
    source_assets: [],
    runs: [run],
    selected_run_id: selectedRunId,
    generation_jobs: [],
    generation_batches: [],
    takes: [take],
    search_rounds: [],
    audio_evidence: [],
    take_acceptance: [],
    taste_evidence: [],
    take_comparisons: [],
    generation_reconciliations: [],
  };

  project.generation_jobs = [{
    id: LYRICS_JOB_ID,
    project_id: PROJECT_ID,
    run_id: selectedRunId,
    source_revision: 1,
    adapter,
    provider: isSuno ? "sunoapi_org" : "elevenlabs",
    model_id: isSuno ? "V5" : "music_v2",
    output_format: isSuno ? "mp3" : "mp3_48000_192",
    compiler_version: isSuno ? "sunoapi-org-v1" : "eleven-music-v1",
    vocal_status: "required",
    duration_mode: "custom",
    duration_ms: 90_000,
    duration_contract: isSuno ? "provider_inferred_target" : "exact_requested",
    projection_route: isSuno ? "sunoapi_org.custom_vocal" : "eleven_music.simple_prompt",
    request_payload: { prompt: "逆光而行\n别再回头\n穿过长夜\n直到天明" },
    payload_sha256: "5".repeat(64),
    lyrics_sha256: "1".repeat(64),
    request_sha256: "4".repeat(64),
    local_idempotency_key_hash: "6".repeat(64),
    quote: {
      rate_usd_per_minute: null,
      pricing_observed_at: new Date().toISOString(),
      pricing_source_url: "https://example.invalid/lyrics-ui",
      estimated_cost_usd: null,
      max_cost_usd: null,
      expires_at: new Date(Date.now() + 60_000).toISOString(),
    },
    terms_attested: true,
    status: "VERIFIED",
    provider_song_id: isSuno ? "suno-task-lyrics-ui" : "eleven-task-lyrics-ui",
    provider_output_ids: [isSuno ? "suno-audio-lyrics-ui" : "eleven-audio-lyrics-ui"],
    provider_completion_status: "SUCCESS",
    provider_callback_delivery_status: "NOT_APPLICABLE",
    provider_reported_duration_ms: 90_000,
    take_id: TAKE_ID,
    take_ids: [TAKE_ID],
    quarantine_path: null,
    quarantine_paths: [],
    error: null,
    created_at: new Date().toISOString(),
    authorized_at: new Date().toISOString(),
    submitted_at: new Date().toISOString(),
    completed_at: new Date().toISOString(),
  }];
  return project;
}

async function installLyricsFidelityApi(page: Page, options: {
  adapter: "sunoapi_org" | "eleven_music";
  initialFidelity: JsonObject | null;
  verifiedFidelity?: JsonObject;
}) {
  const project = lyricsFidelityProject(options.adapter, options.initialFidelity);
  const selectedRunId = String(project.selected_run_id);
  const verificationRequests: Array<{ method: string; pathname: string }> = [];
  const forbiddenMutations: string[] = [];
  const unknownRequests: string[] = [];

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const method = request.method();
    const pathname = new URL(request.url()).pathname;

    if (method === "POST" && pathname === `/api/amd/generation-jobs/${LYRICS_JOB_ID}/verify-lyrics`) {
      verificationRequests.push({ method, pathname });
      const take = (project.takes as JsonObject[])[0];
      take.lyrics_fidelity = structuredClone(options.verifiedFidelity ?? deviatedLyricsReport());
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(project.takes),
      });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
      return;
    }
    if (method === "GET" && pathname === "/api/amd/projects/summaries") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    if (method === "GET" && pathname === "/api/amd/projects/trash") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/runs/${selectedRunId}/recovery`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          version: "run-recovery-v1",
          project_id: PROJECT_ID,
          run_id: selectedRunId,
          status: "SUCCEEDED",
          category: "ready_to_listen",
          primary_action: "listen",
          can_resume: false,
          can_create_corrective_revision: true,
          active_child_run_id: null,
          summary: "当前版本可试听，歌词核验是独立证据。",
          effect_boundary: "只读恢复判定：零凭据读取、零仓库写入、零外部请求。",
          quality_review: null,
          credential_reads: 0,
          repository_writes: 0,
          external_requests: 0,
        }),
      });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}/media-health`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "READY",
          project_id: PROJECT_ID,
          checked_at: new Date().toISOString(),
          checksum_verification: "FULL",
          entries: [{ project_id: PROJECT_ID, asset_id: TAKE_ID, asset_type: "take", filename: (project.takes as JsonObject[])[0].filename, status: "READY", reason: "registered physical file is present and verified", expected_size_bytes: 16044, observed_size_bytes: 16044, checksum_verified: true }],
          ready_count: 1,
          degraded_count: 0,
        }),
      });
      return;
    }
    if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    if (method === "GET" && pathname === `/api/amd/takes/${TAKE_ID}/audio`) {
      await route.fulfill({ status: 200, contentType: "audio/mpeg", body: silentWav() });
      return;
    }
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
      forbiddenMutations.push(`${method} ${pathname}`);
      await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "Lyrics UI fixture forbids this mutation" }) });
      return;
    }
    unknownRequests.push(`${method} ${pathname}`);
    await route.fulfill({ status: 501, contentType: "application/json", body: JSON.stringify({ detail: `No lyrics UI fixture for ${method} ${pathname}` }) });
  });

  return { verificationRequests, forbiddenMutations, unknownRequests };
}

async function expectClosed(page: Page, selector: string) {
  const disclosure = page.locator(selector);
  await expect(disclosure).toHaveCount(1);
  await expect(disclosure).not.toHaveAttribute("open", "");
  expect(await disclosure.evaluate((element) => (element as HTMLDetailsElement).open)).toBe(false);
}

async function installIsolatedHomeApi(page: Page) {
  const mutationRequests: string[] = [];
  const unknownRequests: string[] = [];
  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const method = request.method();
    const pathname = new URL(request.url()).pathname;
    if (
      method === "GET" &&
      ["/api/amd/projects/summaries", "/api/amd/projects/trash"].includes(pathname)
    ) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: "[]",
      });
      return;
    }
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
      mutationRequests.push(`${method} ${pathname}`);
      await route.fulfill({
        status: 409,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Home UI fixture forbids mutations" }),
      });
      return;
    }
    unknownRequests.push(`${method} ${pathname}`);
    await route.fulfill({
      status: 501,
      contentType: "application/json",
      body: JSON.stringify({ detail: `No home UI fixture for ${method} ${pathname}` }),
    });
  });
  return { mutationRequests, unknownRequests };
}

test.describe("M1 creation path — isolated UI contract", () => {
  test("an unknown provider stays frozen while the user can explicitly continue only the never-started jobs", async ({ page }) => {
    const resumeBodies: JsonObject[] = [];
    const project = generationBatchRecoveryProject(true);
    const api = await installIsolatedApi(page, { project, resumeBodies });
    await page.goto(`/project/${PROJECT_ID}`);

    await expect(page.getByText("生成已中断，需要你确认平台结果", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "确认平台没有结果", exact: true })).toBeVisible();
    const confirmation = page.getByRole("group", { name: "继续剩余生成任务确认", exact: true });
    await expect(confirmation).toContainText("MiniMax Music 可能已经生成或扣费");
    await expect(confirmation).toContainText("Mureka 和 SunoAPI.org · 2 个请求");
    await expect(confirmation).toContainText("4 个音乐版本");

    await expect(page.getByRole("button", { name: "修改这版方案", exact: true })).toBeEnabled();
    await page.getByLabel("告诉 Agent 你的试听感受", { exact: true }).fill("保留现在的情绪，但重写歌词里的空泛表达。");
    await expect(page.getByRole("button", { name: /制作下一版/ })).toBeEnabled();
    await expect(page.getByRole("button", { name: /先查清平台结果/ })).toBeDisabled();

    await confirmation.getByRole("button", { name: "继续生成 Mureka 和 SunoAPI.org（2 个请求）", exact: true }).click();
    await expect.poll(() => resumeBodies.length).toBe(1);
    expect(resumeBodies[0]).toEqual({
      expected_batch_preview_sha256: "b".repeat(64),
      authorize: true,
      continue_after_unknown: true,
      acknowledged_unknown_job_ids: ["generation-unknown-minimax"],
      authorized_pending_job_ids: ["generation-pending-mureka", "generation-pending-suno"],
      expected_generation_requests: 2,
      expected_max_paid_outputs: 4,
    });
    expect(api.mutationRequests).toEqual([
      `POST /api/amd/projects/${PROJECT_ID}/generation/batches/batch-unknown-and-pending/resume`,
    ]);
  });

  test("a normal pending-only batch keeps the original resume contract", async ({ page }) => {
    const resumeBodies: JsonObject[] = [];
    const project = generationBatchRecoveryProject(false);
    const api = await installIsolatedApi(page, { project, resumeBodies });
    await page.goto(`/project/${PROJECT_ID}`);

    await expect(page.getByRole("group", { name: "继续剩余生成任务确认", exact: true })).toHaveCount(0);
    await page.getByRole("button", { name: "继续生成 Mureka 和 SunoAPI.org 的 4 个版本", exact: true }).click();
    await expect.poll(() => resumeBodies.length).toBe(1);
    expect(resumeBodies[0]).toEqual({
      expected_batch_preview_sha256: "b".repeat(64),
      authorize: true,
    });
    expect(api.mutationRequests).toEqual([
      `POST /api/amd/projects/${PROJECT_ID}/generation/batches/batch-pending-only/resume`,
    ]);
  });

  test("music type and selected style cues expose an honest pre-submit listening direction", async ({ page }) => {
    const api = await installIsolatedHomeApi(page);
    await page.goto("/");

    const mode = page.locator("label.creation-label").filter({ hasText: "音乐类型" }).locator("select");
    await expect(page.getByText("先探索材料与方向，不预设作品类型", { exact: true })).toBeVisible();
    await mode.selectOption("vocal_song");
    await expect(page.getByText("完整歌词、曲式、演唱与制作方向", { exact: true })).toBeVisible();

    const rnb = page.getByRole("button", { name: "都市 R&B", exact: true });
    await expect(rnb).toHaveAttribute("aria-pressed", "false");
    await rnb.click();
    await page.getByRole("button", { name: "原声质感", exact: true }).click();
    await page.getByRole("button", { name: "渐进推进", exact: true }).click();
    await expect(rnb).toHaveAttribute("aria-pressed", "true");

    const listening = page.getByRole("region", { name: "你会听到的方向", exact: true });
    await expect(listening).toBeVisible();
    await expect(listening).toContainText("节奏");
    await expect(listening).toContainText("切分鼓组与弹性低频推动");
    await expect(listening).toContainText("配器");
    await expect(listening).toContainText("原声吉他、钢琴、弦乐或手打乐器承担清晰角色");
    await expect(listening).toContainText("唱法");
    await expect(listening).toContainText("动态");
    await expect(listening).toContainText("避免");
    await expect(listening).toContainText("不代表尚未生成的音频已经实现");

    const receipt = page.getByRole("region", { name: "提交前选择回执", exact: true });
    await expect(receipt).toContainText("人声歌曲");
    await expect(receipt).toContainText("都市 R&B · 原声质感 · 渐进推进");
    await expect(receipt).toContainText("这是选择记录，不是生成结果");
    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("vocal song and instrumental-space conflict blocks submission and offers both direct fixes", async ({ page }) => {
    const api = await installIsolatedHomeApi(page);
    await page.goto("/");

    await page.locator("textarea[required]").fill("一首克制的人声歌曲");
    const mode = page.locator("label.creation-label").filter({ hasText: "音乐类型" }).locator("select");
    await mode.selectOption("vocal_song");
    const instrumentalSpace = page.getByRole("button", { name: "纯器乐留白", exact: true });
    await instrumentalSpace.click();

    const conflict = page.getByRole("alert").filter({ hasText: "不能同时提交" });
    await expect(conflict).toContainText("人声歌曲需要主唱；纯器乐留白则要求不用主唱");
    const submit = page.getByRole("button", { name: /生成我的方案/ });
    await expect(submit).toBeDisabled();
    await page.locator("form.creation-desk").evaluate((form) =>
      (form as HTMLFormElement).requestSubmit(),
    );
    expect(api.mutationRequests).toEqual([]);

    await page.getByRole("button", { name: "保留人声歌曲，去掉纯器乐留白", exact: true }).click();
    await expect(conflict).toHaveCount(0);
    await expect(instrumentalSpace).toHaveAttribute("aria-pressed", "false");
    await expect(submit).toBeEnabled();

    await instrumentalSpace.click();
    await page.getByRole("button", { name: "改为器乐作品", exact: true }).click();
    await expect(mode).toHaveValue("instrumental_music");
    await expect(instrumentalSpace).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByText("以旋律、和声、律动与音色推进", { exact: true })).toBeVisible();
    await expect(conflict).toHaveCount(0);
    await expect(submit).toBeEnabled();
    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("reference audio asks for rights and borrowing intent before creating a project", async ({ page }) => {
    const api = await installIsolatedHomeApi(page);
    await page.goto("/");

    await page.locator("textarea[required]").fill("从自己的旧作中寻找新的律动方向");
    await page.locator(".upload-button input").setInputFiles({
      name: "reference.mp3",
      mimeType: "audio/mpeg",
      buffer: Buffer.from("isolated-reference-audio"),
    });

    const settings = page.getByRole("region", { name: "参考音频设置", exact: true });
    await expect(settings).toBeVisible();
    await expect(settings).toContainText("当前不会识别歌曲语义、克隆声音或复制旋律");
    await page.getByRole("button", { name: /生成我的方案/ }).click();
    await expect(page.locator(".studio-error")).toContainText("请先选择参考音频的真实权利依据");
    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("reference audio uses its dedicated route and retry resumes the saved draft", async ({ page }) => {
    const projectId = "audio-draft-project";
    const createRequests: JsonObject[] = [];
    const patchRequests: JsonObject[] = [];
    const audioUploads: string[] = [];
    const audioBodies: string[] = [];
    const ordinarySourceRequests: string[] = [];
    let secondAudioAttempts = 0;
    let project: JsonObject | null = null;

    await page.route("**/api/amd/**", async (route) => {
      const request = route.request();
      const method = request.method();
      const pathname = new URL(request.url()).pathname;
      if (
        method === "GET" &&
        ["/api/amd/projects/summaries", "/api/amd/projects/trash"].includes(pathname)
      ) {
        await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
        return;
      }
      if (method === "POST" && pathname === "/api/amd/projects") {
        const source = request.postDataJSON() as JsonObject;
        createRequests.push(source);
        project = {
          schema_version: 16,
          id: projectId,
          revision: 1,
          status: "DRAFT",
          generation_status: "NOT_CONNECTED",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          source,
          source_assets: [],
          runs: [],
          selected_run_id: null,
          generation_jobs: [],
          takes: [],
        };
        await route.fulfill({
          status: 201,
          contentType: "application/json",
          body: JSON.stringify(project),
        });
        return;
      }
      if (method === "GET" && pathname === `/api/amd/projects/${projectId}`) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify(project),
        });
        return;
      }
      if (method === "PATCH" && pathname === `/api/amd/projects/${projectId}`) {
        const payload = request.postDataJSON() as JsonObject;
        patchRequests.push(payload);
        project = {
          ...project,
          revision: Number(project?.revision ?? 0) + 1,
          source: payload.source,
        };
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify(project),
        });
        return;
      }
      if (method === "POST" && pathname === `/api/amd/projects/${projectId}/sources`) {
        ordinarySourceRequests.push(pathname);
        await route.fulfill({
          status: 500,
          contentType: "application/json",
          body: JSON.stringify({ detail: "audio must not use the ordinary source route" }),
        });
        return;
      }
      if (method === "POST" && pathname === `/api/amd/projects/${projectId}/audio-sources`) {
        const body = request.postData() ?? "";
        const filename = body.includes('filename="first.mp3"') ? "first.mp3" : "second.mp3";
        audioUploads.push(filename);
        audioBodies.push(body);
        if (filename === "second.mp3" && secondAudioAttempts++ === 0) {
          await route.fulfill({
            status: 422,
            contentType: "application/json",
            body: JSON.stringify({ detail: "reference audio could not be decoded by the local analyzer" }),
          });
          return;
        }
        const asset = {
          id: `asset-${audioUploads.length}`,
          project_id: projectId,
          revision_added: Number(project?.revision ?? 0) + 1,
          filename,
          relative_path: `_audio/${projectId}/${filename}`,
          sha256: String(audioUploads.length).repeat(64),
          media_type: "audio/mpeg",
          kind: "audio",
          creative_use: "sonic_reference",
          fidelity: "open_interpretation",
          user_note: null,
          size_bytes: filename === "first.mp3" ? 11 : 12,
          analysis_status: "READY_AUDIO_PHYSICAL",
          analysis_boundary: "local physical analysis only",
          extraction_method: null,
          extracted_text: null,
          extracted_text_sha256: null,
          extraction_truncated: false,
          image_width: null,
          image_height: null,
          semantic_analysis: null,
          audio_rights_basis: "owned_or_created",
          audio_borrow_intent: "参考鼓点律动和推进",
          audio_avoid_intent: "不复制具体旋律、歌词或歌手身份。",
          duration_seconds: 30,
          codec: "MP3",
          sample_rate_hz: 44100,
          channels: 2,
          bitrate_bps: 320000,
          deterministic_audio_analysis: null,
          active: true,
          created_at: new Date().toISOString(),
        };
        project = {
          ...project,
          revision: Number(project?.revision ?? 0) + 1,
          source_assets: [...((project?.source_assets as JsonObject[]) ?? []), asset],
        };
        await route.fulfill({
          status: 201,
          contentType: "application/json",
          body: JSON.stringify(asset),
        });
        return;
      }
      if (method === "POST" && pathname === `/api/amd/projects/${projectId}/runs/preflight`) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            execution_available: false,
            preflight_id: "a".repeat(64),
            source_revision: Number(project?.revision ?? 1),
            compiled_at: new Date().toISOString(),
            work_order_sha256: "b".repeat(64),
          }),
        });
        return;
      }
      await route.fulfill({
        status: 501,
        contentType: "application/json",
        body: JSON.stringify({ detail: `No audio home fixture for ${method} ${pathname}` }),
      });
    });

    await page.goto("/");
    const inspiration = page.locator("textarea[required]");
    await inspiration.fill("从自己的旧作中寻找新的律动方向");
    await page.locator(".upload-button input").setInputFiles([
      { name: "first.mp3", mimeType: "audio/mpeg", buffer: Buffer.alloc(11, 1) },
      { name: "second.mp3", mimeType: "audio/mpeg", buffer: Buffer.alloc(12, 2) },
    ]);
    const audioSettings = page.getByRole("region", { name: "参考音频设置", exact: true });
    await audioSettings.locator("label").filter({ hasText: "权利依据" }).locator("select").selectOption("owned_or_created");
    await audioSettings.locator("label").filter({ hasText: "想参考什么" }).locator("input").fill("参考鼓点律动和推进");
    await page.getByRole("button", { name: /生成我的方案/ }).click();

    await expect(page.locator(".studio-error")).toContainText("“second.mp3”上传失败");
    await expect(page.locator(".studio-error")).toContainText("扩展名与真实音频不符，或文件无法正常解码");
    await expect(page.getByRole("link", { name: /打开已保存作品/ })).toHaveAttribute(
      "href",
      `/project/${projectId}`,
    );

    await inspiration.fill("从自己的旧作中寻找新的律动方向，并把副歌推得更开");
    await page.getByRole("button", { name: /生成我的方案/ }).click();
    await expect(page.locator(".studio-error")).toContainText("Agent 当前未连接");

    expect(createRequests).toHaveLength(1);
    expect(patchRequests).toHaveLength(1);
    expect(patchRequests[0].expected_revision).toBe(2);
    expect((patchRequests[0].source as JsonObject).inspiration).toContain("副歌推得更开");
    expect(audioUploads).toEqual(["first.mp3", "second.mp3", "second.mp3"]);
    expect(ordinarySourceRequests).toEqual([]);
    for (const body of audioBodies) {
      expect(body).toContain("owned_or_created");
      expect(body).toContain("参考鼓点律动和推进");
      expect(body).toContain("不复制具体旋律、歌词或歌手身份。");
    }
  });

  test("creation exposes three explicit lyric-fidelity choices without forcing one hard contract", async ({ page }) => {
    const api = await installIsolatedApi(page);
    await page.goto("/");

    await page.locator("details.creation-options > summary").click();
    await page.getByRole("button", { name: /人声歌曲/ }).click();
    const fidelity = page.getByLabel("Agent 如何使用这些歌词", { exact: true });
    await expect(fidelity).toBeVisible();
    await expect(fidelity).toHaveValue("preserve_meaning");
    await expect(fidelity.locator("option")).toHaveCount(3);
    await fidelity.selectOption("preserve_exact");
    await expect(fidelity).toHaveValue("preserve_exact");
    await fidelity.selectOption("inspiration_only");
    await expect(fidelity).toHaveValue("inspiration_only");

    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("Critic score stays folded and the main review names unresolved audio evidence", async ({ page }) => {
    const api = await installIsolatedApi(page);
    await page.goto(`/project/${PROJECT_ID}?step=evidence`);

    await expect(page.getByRole("tab", { name: "详情", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(page.getByRole("heading", { name: /项文字方向风险/ })).toBeVisible();
    await expect(page.getByText("必须留到真实音频中判断", { exact: true })).toBeVisible();
    const rawScore = page.locator("details.critic-raw-score");
    await expect(rawScore).not.toHaveAttribute("open", "");
    await expect(rawScore.getByText(/\/ 100$/)).toBeHidden();
    await rawScore.locator("summary").click();
    await expect(rawScore.getByText(/\/ 100$/)).toBeVisible();
    await expect(rawScore).toContainText("不可用于跨版本比较");

    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("generation confirmation explains the missing right attestation next to the disabled action", async ({ page }) => {
    const api = await installIsolatedApi(page);
    await page.goto(`/project/${PROJECT_ID}?step=generation`);

    await page.locator("details.generation-create-disclosure > summary").click();
    await expect(page.getByText("本次一次任务会返回并计费 2 个版本。", { exact: true })).toHaveCount(0);
    const submit = page.getByRole("button", { name: "确认生成新版本", exact: true });
    await expect(submit).toBeDisabled();
    await expect(page.getByText("下一步：先确认素材权利，生成按钮才会启用。", { exact: true })).toBeVisible();
    await page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ }).check();
    await expect(submit).toBeEnabled();
    await expect(page.getByText(/下一步会真实提交一首作品/)).toBeVisible();

    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("generation submission keeps progress and failure feedback beside the confirmation action", async ({ page }) => {
    const api = await installIsolatedApi(page);
    const confirmations: JsonObject[] = [];
    await page.route(`**/api/amd/projects/${PROJECT_ID}/generation/confirm`, async (route) => {
      confirmations.push(route.request().postDataJSON() as JsonObject);
      await new Promise((resolve) => setTimeout(resolve, 80));
      await route.fulfill({
        status: 422,
        contentType: "application/json",
        body: JSON.stringify({ detail: { reason: "当前方案无法投影到可用音乐模型" } }),
      });
    });
    await page.goto(`/project/${PROJECT_ID}?step=generation`);

    await page.locator("details.generation-create-disclosure > summary").click();
    await page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ }).check();
    await page.getByRole("button", { name: "确认生成新版本", exact: true }).click();
    await expect(page.getByRole("button", { name: "正在提交这一次请求…", exact: true })).toBeDisabled();
    await expect(page.locator(".generation-submit-feedback .truth-error")).toContainText("当前方案无法投影到可用音乐模型");
    await expect(page.locator(".take-import .truth-error")).toHaveCount(0);
    expect(confirmations).toHaveLength(1);
    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("persisted rejection replaces transient submission copy and safely offers a newly authorized retry", async ({ page }) => {
    const api = await installIsolatedApi(page);
    const confirmations: JsonObject[] = [];
    const project = structuredClone(isolatedProject());
    const runId = String(project.selected_run_id);
    let confirmationAccepted = false;
    let projectReadsAfterConfirmation = 0;
    const generationJob = (status: "SUBMITTING" | "REJECTED") => ({
      id: "generation-job-rejected",
      project_id: PROJECT_ID,
      run_id: runId,
      source_revision: project.revision,
      adapter: "mureka_music",
      provider: "mureka",
      model_id: "auto",
      output_format: "mp3_44100_256",
      compiler_version: "mureka-music-intent-v1",
      vocal_status: "required",
      duration_mode: "custom",
      duration_ms: 90000,
      duration_contract: "provider_inferred_target",
      projection_route: "mureka_music.text_lyrics",
      request_payload: {},
      payload_sha256: "b".repeat(64),
      request_sha256: "c".repeat(64),
      local_idempotency_key_hash: "d".repeat(64),
      quote: {
        rate_usd_per_minute: null,
        pricing_observed_at: new Date().toISOString(),
        pricing_source_url: "https://example.invalid/provider",
        estimated_cost_usd: null,
        max_cost_usd: null,
        max_generation_requests: 1,
        expires_at: new Date(Date.now() + 60000).toISOString(),
      },
      terms_attested: true,
      status,
      provider_song_id: null,
      provider_reported_duration_ms: null,
      take_id: null,
      quarantine_path: null,
      error: status === "REJECTED" ? {
        code: "MUREKA_REQUEST_REJECTED",
        message: "Invalid Request, The prompt exceeds 1024 characters.",
        ambiguous_submission: false,
      } : null,
      created_at: new Date().toISOString(),
      authorized_at: new Date().toISOString(),
      submitted_at: new Date().toISOString(),
      completed_at: status === "REJECTED" ? new Date().toISOString() : null,
    });
    await page.route(`**/api/amd/projects/${PROJECT_ID}`, async (route) => {
      const current = structuredClone(project);
      if (confirmationAccepted) {
        projectReadsAfterConfirmation += 1;
        current.generation_jobs = [generationJob(projectReadsAfterConfirmation >= 2 ? "REJECTED" : "SUBMITTING")];
      }
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(current),
      });
    });
    await page.route(`**/api/amd/projects/${PROJECT_ID}/generation/confirm`, async (route) => {
      confirmations.push(route.request().postDataJSON() as JsonObject);
      confirmationAccepted = true;
      await route.fulfill({
        status: 202,
        contentType: "application/json",
        body: JSON.stringify(generationJob("SUBMITTING")),
      });
    });
    await page.goto(`/project/${PROJECT_ID}?step=generation`);

    await page.locator("details.generation-create-disclosure > summary").click();
    await page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ }).check();
    await page.getByRole("button", { name: "确认生成新版本", exact: true }).click();
    await expect(page.locator(".generation-job")).toHaveAttribute("data-status", "SUBMITTING");
    await expect(page.locator(".generation-job")).toHaveAttribute("data-status", "REJECTED", { timeout: 5000 });
    await expect(page.getByRole("heading", { name: "平台明确拒绝", exact: true })).toBeVisible();
    await expect(page.getByText("生成服务认为这次音乐交接内容过长", { exact: true })).toBeVisible();
    await expect(page.getByText(/这是明确拒绝，不是结果未知/)).toBeVisible();
    await expect(page.locator(".generation-submit-feedback .generation-notice")).toHaveCount(0);
    await expect(page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ })).not.toBeChecked();
    const retry = page.getByRole("button", { name: "确认生成修正版", exact: true });
    await expect(retry).toBeDisabled();
    await page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ }).check();
    await expect(retry).toBeEnabled();
    expect(confirmations).toHaveLength(1);
    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("home presents one primary creation path and keeps expert options folded", async ({ page }) => {
    const api = await installIsolatedApi(page);
    await page.goto("/");

    await expect(page.getByRole("heading", { name: /从一句话开始/ })).toBeVisible();
    await expect(page.getByLabel("描述你的音乐想法")).toBeVisible();

    const primaryActions = page.locator(".creation-composer .primary-action:visible");
    await expect(primaryActions).toHaveCount(1);
    const start = page.getByRole("button", { name: "开始创作", exact: true });
    await expect(start).toBeVisible();
    await expect(start).toBeDisabled();

    await expectClosed(page, "details.creation-options");
    await expect(page.getByLabel("项目名", { exact: true })).toBeHidden();
    await page.getByLabel("描述你的音乐想法").fill("雨停以后，做一首克制但有希望的器乐作品");
    await expect(start).toBeEnabled();

    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("selected project with a Take opens listening first and preserves step in the URL", async ({ page }) => {
    const api = await installIsolatedApi(page);
    await page.goto(`/project/${PROJECT_ID}`);

    await expect(page.getByRole("heading", { name: "暮色信号", exact: true })).toBeVisible();
    await expect(page).toHaveURL(new RegExp(`/project/${PROJECT_ID}\\?step=generation$`));

    const workspaceTabs = page.getByRole("tablist", { name: "工作区面板" }).getByRole("tab");
    await expect(workspaceTabs).toHaveCount(3);
    await expect(workspaceTabs.nth(0)).toHaveText("创作方案");
    await expect(workspaceTabs.nth(1)).toHaveText("试听与修改");
    await expect(workspaceTabs.nth(2)).toHaveText("详情");
    await expect(page.getByRole("tab", { name: "试听与修改" })).toHaveAttribute("aria-selected", "true");

    await expectClosed(page, "details.source-library-disclosure");
    await expectClosed(page, "details.run-history-disclosure");

    const listeningAction = page.getByRole("button", { name: "开始试听", exact: true });
    await expect(listeningAction).toHaveCount(1);
    await expect(listeningAction).toBeVisible();
    await expect(page.locator("#project-next-step .primary-action:visible")).toHaveCount(1);
    await expect(page.getByLabel("试听 暮色信号-v1.wav", { exact: true })).toBeVisible();

    await expectClosed(page, "details.generation-create-disclosure");
    await expectClosed(page, "details.take-review-disclosure");
    await expectClosed(page, "details.generation-package-disclosure");
    await expectClosed(page, "details.take-import-disclosure");

    await page.getByRole("tab", { name: "创作方案" }).click();
    await expect(page).toHaveURL(new RegExp(`/project/${PROJECT_ID}\\?step=direction$`));
    await page.getByRole("tab", { name: "详情" }).click();
    await expect(page).toHaveURL(new RegExp(`/project/${PROJECT_ID}\\?step=evidence$`));

    await page.reload();
    await expect(page.getByRole("tab", { name: "详情" })).toHaveAttribute("aria-selected", "true");
    await expect(page).toHaveURL(new RegExp(`/project/${PROJECT_ID}\\?step=evidence$`));

    expect(api.mutationRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("Suno lyric deviation stays separate from verified-file provenance and exposes timeline evidence", async ({ page }) => {
    const api = await installLyricsFidelityApi(page, {
      adapter: "sunoapi_org",
      initialFidelity: deviatedLyricsReport(),
    });
    await page.goto(`/project/${PROJECT_ID}?step=generation`);

    await expect(page.getByText("文件已核验", { exact: true })).toBeVisible();
    const lyricsSheet = page.locator("details.lyrics-sheet:not(.audio-qc-details)");
    await expect(lyricsSheet.locator("summary").first()).toContainText("提交给平台的歌词");
    await expect(lyricsSheet.locator("article").first()).toContainText("逆光而行");
    await expect(page.getByText("实际演唱有偏离", { exact: true })).toBeVisible();
    await expect(page.getByText(/音频文件仍完整，但不能称为歌词已遵守/)).toBeVisible();

    const metrics = page.locator(".lyrics-fidelity-metrics");
    await expect(metrics).toContainText("提交回显 不一致");
    await expect(metrics).toContainText("顺序覆盖 50%");
    await expect(metrics).toContainText("漏唱 2");
    await expect(metrics).toContainText("额外重复 1");
    await expect(metrics).toContainText("乱序 1");

    const timeline = page.locator("details.actual-lyrics-evidence");
    await timeline.locator("summary").click();
    await expect(timeline).toContainText("0:04");
    await expect(timeline).toContainText("逆光而行");
    await expect(timeline).toContainText("0:19");

    expect(api.verificationRequests).toEqual([]);
    expect(api.forbiddenMutations).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("unverified Suno lyrics call only the bounded verification endpoint and refresh the evidence", async ({ page }) => {
    const api = await installLyricsFidelityApi(page, {
      adapter: "sunoapi_org",
      initialFidelity: null,
      verifiedFidelity: deviatedLyricsReport(),
    });
    await page.goto(`/project/${PROJECT_ID}?step=generation`);

    await expect(page.getByText("文件已核验", { exact: true })).toBeVisible();
    await expect(page.getByText("尚未核验实际演唱", { exact: true })).toBeVisible();
    await expect(page.locator(".lyrics-fidelity-metrics")).toHaveCount(0);

    await page.getByRole("button", { name: "核验实际演唱", exact: true }).click();

    await expect(page.getByText("歌词核验已更新。文件完整与歌词是否唱对会分别显示。", { exact: true })).toBeVisible();
    await expect(page.getByText("实际演唱有偏离", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "重新核验", exact: true })).toBeVisible();
    await expect(page.locator(".lyrics-fidelity-metrics")).toContainText("顺序覆盖 50%");
    expect(api.verificationRequests).toEqual([{
      method: "POST",
      pathname: `/api/amd/generation-jobs/${LYRICS_JOB_ID}/verify-lyrics`,
    }]);
    expect(api.forbiddenMutations).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("non-Suno generated audio shows submitted plan lyrics without claiming actual performance evidence", async ({ page }) => {
    const api = await installLyricsFidelityApi(page, {
      adapter: "eleven_music",
      // A stale provider report must remain hidden when the selected Take is
      // not a Suno result; only its submitted plan lyrics are safe to show.
      initialFidelity: deviatedLyricsReport(),
    });
    await page.goto(`/project/${PROJECT_ID}?step=generation`);

    await expect(page.getByText("文件已核验", { exact: true })).toBeVisible();
    const lyricsSheet = page.locator("details.lyrics-sheet:not(.audio-qc-details)");
    await expect(lyricsSheet.locator("summary").first()).toContainText("该方案提交的歌词");
    await expect(lyricsSheet.locator("article").first()).toContainText("逆光而行");
    await expect(page.locator(".lyrics-fidelity")).toHaveCount(0);
    await expect(page.getByRole("button", { name: /核验实际演唱|重新核验/ })).toHaveCount(0);
    await expect(page.getByText("实际演唱有偏离", { exact: true })).toHaveCount(0);
    await expect(page.getByText("查看平台时间轴中的实际演唱顺序", { exact: true })).toHaveCount(0);

    expect(api.verificationRequests).toEqual([]);
    expect(api.forbiddenMutations).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("a newer blocked Run is surfaced without replacing the selected successful generation basis", async ({ page }) => {
    const api = await installNewerBlockedProjectApi(page);
    await page.goto(`/project/${PROJECT_ID}`);

    await expect(page.getByRole("tab", { name: "创作方案" })).toHaveAttribute("aria-selected", "true");
    await expect(page.locator(".run-history-disclosure summary")).toContainText("V2 · 本地参照方案 · 失败");
    await expect(page.locator(".selected-version-safety-note")).toContainText("正在处理更新的 V2 · 失败");
    await expect(page.locator(".selected-version-safety-note")).toContainText("已选成功版 V1 仍是音乐生成基准");
    await expect(page.locator("#project-next-step .primary-action")).toHaveText("查看问题与下一步");

    await page.getByRole("tab", { name: "试听与修改" }).click();
    await expect(page.locator(".generation-route-summary")).toHaveCount(0);
    await expect(page.locator(".generation-model-selector")).toHaveCount(0);
    await expect(page.locator(".blocked-generation-route")).toBeVisible();

    await page.goto(`/project/${PROJECT_ID}?run=${api.selectedRunId}&step=generation`);
    await expect(page.getByRole("tab", { name: "试听与修改" })).toHaveAttribute("aria-selected", "true");
    await expect(page.getByLabel("试听 暮色信号-v1.wav", { exact: true })).toBeVisible();
    await expect(page.locator(".selected-version-safety-note")).toHaveCount(0);
    expect(api.mutationRequests).toEqual([]);
  });

  test("quality guard exposes one recovery CTA, folds evidence, and stops at zero-call preflight", async ({ page }) => {
    const api = await installQualityRecoveryApi(page);
    await page.goto(`/project/${PROJECT_ID}`);

    await expect(page.locator(".project-stage-mark")).toContainText("修复方案");
    for (const tabName of ["创作方案", "试听与修改", "详情"]) {
      await page.getByRole("tab", { name: tabName, exact: true }).click();
      await expect(page.locator("#project-next-step .primary-action:visible")).toHaveCount(1);
      await expect(page.locator("#project-next-step .primary-action")).toHaveText(tabName === "创作方案" ? "查看问题与下一步" : "回到创作方案处理");
    }

    await page.locator("#project-next-step .primary-action").click();
    await expect(page.getByRole("tab", { name: "创作方案" })).toHaveAttribute("aria-selected", "true");
    await expect(page.locator("#run-recovery-primary")).toBeVisible();
    await expect(page.getByText("V4 成果保留", { exact: true })).toBeVisible();
    await expect(page.getByText("Critic 自评不能覆盖确定性规则", { exact: true })).toBeVisible();

    const evidence = page.locator("details.quality-review-details");
    await expect(evidence).not.toHaveAttribute("open", "");
    await expect(page.getByText("孤舟已过万重山", { exact: true })).toBeHidden();
    await evidence.locator("summary").click();
    await expect(page.getByText("缺失的用户原词 · 4 行", { exact: true })).toBeVisible();
    await expect(page.getByText("Song Plan 额外行次（含重复） · 10 行次", { exact: true })).toBeVisible();
    await expect(page.getByText("Song Plan 与 Package 两份歌词不一致", { exact: true })).toBeVisible();

    const instruction = page.getByLabel(/修复指令/);
    await expect(instruction).toHaveValue(api.qualityReview.recommended_instruction);
    await page.getByRole("button", { name: "按原歌词创建修复方案", exact: true }).click();
    await expect(page.getByRole("heading", { name: "先核对纠错范围与最高用量，再决定是否创建修复版" })).toBeVisible();
    await expect(page.getByText("零外部调用纠错预检；尚未创建 Run，也没有调用音乐生成 Provider。", { exact: true })).toBeVisible();
    expect(api.preflightRequests).toEqual([{ engine: "deepseek", instruction: api.qualityReview.recommended_instruction }]);
    expect(api.revisionRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  test("quality recovery keeps execution closed when recovery or preflight fails", async ({ page }) => {
    const unavailable = await installQualityRecoveryApi(page, { recoveryError: true });
    await page.goto(`/project/${PROJECT_ID}`);
    await expect(page.locator("#project-next-step .primary-action:visible")).toHaveCount(1);
    await expect(page.getByRole("button", { name: "重新加载恢复方式", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "按原歌词创建修复方案", exact: true })).toHaveCount(0);
    expect(unavailable.preflightRequests).toEqual([]);
    expect(unavailable.revisionRequests).toEqual([]);

    await page.unroute("**/api/amd/**");
    const rejected = await installQualityRecoveryApi(page, { preflightError: true });
    await page.reload();
    await page.getByRole("button", { name: "按原歌词创建修复方案", exact: true }).click();
    await expect(page.locator(".quality-repair-action .truth-error")).toContainText("纠错预检已失效，请重新读取恢复合同");
    await expect(page.locator(".run-preflight-sheet")).toHaveCount(0);
    expect(rejected.preflightRequests).toHaveLength(1);
    expect(rejected.revisionRequests).toEqual([]);
  });

  test("quality parent waiting on a corrective child offers executable top and landing actions", async ({ page }) => {
    const api = await installQualityRecoveryApi(page, { activeChild: true });
    await page.goto(`/project/${PROJECT_ID}?run=${api.runId}&step=direction`);
    await expect(page.locator("#project-next-step .primary-action")).toHaveText("查看问题与下一步");
    await expect(page.getByRole("button", { name: "查看纠错版本 · 等待运行完成", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "按原歌词创建修复方案", exact: true })).toHaveCount(0);

    await page.locator("#project-next-step .primary-action").click();
    await expect(page).toHaveURL(new RegExp(`run=${api.activeChildId}`));
    await expect(page.locator(".run-history-disclosure summary")).toContainText("V5");
    await expect(page.locator(".run-history-disclosure summary")).toContainText("运行中");

    await page.locator(".run-history-disclosure summary").click();
    await page.getByRole("button", { name: /^V4/ }).click();
    await expect(page.getByRole("button", { name: "查看纠错版本 · 等待运行完成", exact: true })).toBeVisible();
    await page.getByRole("button", { name: "查看纠错版本 · 等待运行完成", exact: true }).click();
    await expect(page).toHaveURL(new RegExp(`run=${api.activeChildId}`));
    expect(api.preflightRequests).toEqual([]);
    expect(api.revisionRequests).toEqual([]);
    expect(api.unknownRequests).toEqual([]);
  });

  for (const stopped of [
    { name: "resumable failed", status: "FAILED", category: "resumable_failure", primaryAction: "resume", canResume: true, topLabel: "从失败阶段继续", cardLabel: "从失败阶段继续 · 新增最多 1 次文字请求" },
    { name: "resumable interrupted", status: "INTERRUPTED", category: "resumable_failure", primaryAction: "resume", canResume: true, topLabel: "继续未完成的方案", cardLabel: "从中断阶段继续" },
    { name: "cancelled", status: "CANCELLED", category: "cancelled", primaryAction: "start_new_run", canResume: false, cardLabel: "让 Agent 另起一条策略" },
    { name: "terminal failed", status: "FAILED", category: "terminal_failure", primaryAction: "start_new_run", canResume: false, cardLabel: "让 Agent 另起一条策略" },
  ] as const) {
    test(`${stopped.name} keeps one projected action on every tab`, async ({ page }) => {
      const api = await installStoppedRecoveryApi(page, stopped);
      await page.goto(`/project/${PROJECT_ID}`);
      for (const tabName of ["创作方案", "试听与修改", "详情"]) {
        await page.getByRole("tab", { name: tabName, exact: true }).click();
        await expect(page.locator("#project-next-step .primary-action:visible")).toHaveCount(1);
        await expect(page.locator("#project-next-step .primary-action")).toHaveText(tabName === "创作方案" ? "查看问题与下一步" : "回到创作方案处理");
        if (tabName === "试听与修改") {
          await expect(page.locator(".generation-route-summary")).toHaveCount(0);
          await expect(page.locator(".generation-model-selector")).toHaveCount(0);
          await expect(page.locator(".blocked-generation-route")).toBeVisible();
        }
      }
      await page.locator("#project-next-step .primary-action").click();
      await expect(page.getByRole("tab", { name: "创作方案" })).toHaveAttribute("aria-selected", "true");
      await expect(page.getByRole("button", { name: stopped.cardLabel, exact: true })).toBeVisible();
      await expect(page.locator("details.run-review-details")).not.toHaveAttribute("open", "");
      if (stopped.primaryAction === "resume") {
        await expect.poll(() => api.mutationRequests.filter((item) => item.endsWith("/resume"))).toHaveLength(1);
      } else {
        expect(api.mutationRequests).toEqual([]);
      }
    });
  }

  test("automatic recovery and start-new landing actions call only their isolated endpoints", async ({ page }) => {
    const resumable = { status: "FAILED", category: "resumable_failure", primaryAction: "resume", canResume: true } as const;
    const resumed = await installStoppedRecoveryApi(page, resumable, { mutationResult: "success" });
    await page.goto(`/project/${PROJECT_ID}`);
    await expect.poll(() => resumed.mutationRequests.filter((item) => item.endsWith("/resume"))).toHaveLength(1);
    expect(resumed.mutationRequests).toEqual([`POST /api/amd/runs/${resumed.runId}/resume`]);
    expect(resumed.counters.projectGets).toBeGreaterThanOrEqual(2);

    await page.goto("about:blank");
    await page.unroute("**/api/amd/**");
    const cancelled = { status: "CANCELLED", category: "cancelled", primaryAction: "start_new_run", canResume: false } as const;
    const started = await installStoppedRecoveryApi(page, cancelled, { mutationResult: "success" });
    await page.goto(`/project/${PROJECT_ID}`);
    await page.locator("#project-next-step .primary-action").click();
    await page.getByRole("button", { name: "让 Agent 另起一条策略", exact: true }).click();
    await expect(page.locator("#project-next-step-title")).toContainText("正在");
    expect(started.mutationRequests).toEqual([
      `POST /api/amd/projects/${PROJECT_ID}/runs/preflight`,
      `POST /api/amd/projects/${PROJECT_ID}/runs`,
    ]);
    expect(started.counters.projectGets).toBeGreaterThanOrEqual(2);
  });

  test("resume and start-new landing actions surface isolated API failures", async ({ page }) => {
    const resumable = { status: "FAILED", category: "resumable_failure", primaryAction: "resume", canResume: true } as const;
    const resumeRejected = await installStoppedRecoveryApi(page, resumable, { mutationResult: "error" });
    await page.goto(`/project/${PROJECT_ID}`);
    await expect.poll(() => resumeRejected.mutationRequests.filter((item) => item.endsWith("/resume"))).toHaveLength(1);
    await expect(page.locator("#run-review-recovery .truth-error")).toContainText("续跑锁已变化，请重新读取恢复方式");
    expect(resumeRejected.mutationRequests).toEqual([`POST /api/amd/runs/${resumeRejected.runId}/resume`]);
    expect(resumeRejected.counters.projectGets).toBeGreaterThanOrEqual(1);

    await page.goto("about:blank");
    await page.unroute("**/api/amd/**");
    const cancelled = { status: "CANCELLED", category: "cancelled", primaryAction: "start_new_run", canResume: false } as const;
    const startRejected = await installStoppedRecoveryApi(page, cancelled, { mutationResult: "error" });
    await page.goto(`/project/${PROJECT_ID}`);
    await page.locator("#project-next-step .primary-action").click();
    await page.getByRole("button", { name: "让 Agent 另起一条策略", exact: true }).click();
    await expect(page.locator(".workspace-error")).toContainText("新方案预检失败，请重新确认项目版本");
    expect(startRejected.mutationRequests).toEqual([`POST /api/amd/projects/${PROJECT_ID}/runs/preflight`]);
    expect(startRejected.counters.projectGets).toBeGreaterThanOrEqual(1);
  });

  for (const viewport of [
    { width: 390, height: 844 },
    { width: 320, height: 568 },
  ]) {
    test(`home keeps the primary CTA in the first viewport at ${viewport.width}×${viewport.height}`, async ({ page }) => {
      const api = await installIsolatedApi(page);
      await page.setViewportSize(viewport);
      await page.goto("/");

      const start = page.getByRole("button", { name: "开始创作", exact: true });
      await expect(start).toHaveCount(1);
      await expect(start).toBeVisible();
      const box = await start.boundingBox();
      expect(box).not.toBeNull();
      expect(box!.x).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width).toBeLessThanOrEqual(viewport.width + 1);
      expect(box!.y).toBeGreaterThanOrEqual(0);
      expect(box!.y + box!.height).toBeLessThanOrEqual(viewport.height + 1);

      const dimensions = await page.evaluate(() => ({
        clientWidth: document.documentElement.clientWidth,
        scrollWidth: document.documentElement.scrollWidth,
      }));
      expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
      await expectClosed(page, "details.creation-options");

      expect(api.mutationRequests).toEqual([]);
      expect(api.unknownRequests).toEqual([]);
    });
  }
});
