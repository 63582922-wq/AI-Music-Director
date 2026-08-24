import type { Page } from "@playwright/test";
import { expect, test } from "@playwright/test";

const PROJECT_ID = "listening-project";
const RUN_ID = "listening-run";
const TAKE_ID = "listening-take";
const TAKE_ID_2 = "listening-take-2";
const TAKE_ID_3 = "listening-take-3";
const PAIR_JOB_ID = "listening-pair-job";

type ListeningApiOptions = {
  previewFailure?: boolean;
  previewBodies?: Array<Record<string, unknown>>;
  confirmationBodies?: Array<Record<string, unknown>>;
  pairedComparison?: boolean;
  comparisonFailure?: boolean;
  comparisonBodies?: Array<Record<string, unknown>>;
};

function silentWav(): Buffer {
  const sampleRate = 8_000;
  const samples = sampleRate * 3;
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

function listeningProject(takeCount = 1, evaluated = false, evaluationScore = 3, pairedComparison = false) {
  const createdAt = "2026-08-09T06:00:00Z";
  const source = {
    title: "暮色信号",
    inspiration: "雨停以后，城市边缘出现一束迟到的暖光",
    creation_mode: "instrumental_music",
    intent: "克制而有希望的短片配乐",
    keywords: ["克制", "温暖"],
    style_tags: ["电影配乐"],
    target_duration_seconds: 90,
    vocals: "instrumental",
    lyrics_language: "中文",
    lyrics_seed: null,
    lyrics_fidelity: "preserve_meaning",
    vocal_direction: null,
    reference_notes: null,
  };
  const run = {
    id: RUN_ID,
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
      creative_brief: null,
      emotion_profile: null,
      music_dna: null,
      song_plan: null,
      arrangement: [],
      vocal_design: null,
      sound_plan: null,
      generation_package: {
        adapter_mode: "manual_only",
        generation_status: "READY",
        vocal_status: "forbidden",
        prompt_zh: "克制的雨后暖光",
        prompt_en: "restrained warm light after rain",
        negative_guidance: ["不要持续堆叠"],
        structural_notes: [],
        lyric_direction: null,
        lyric_content: null,
        provenance_note: "隔离试听测试",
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
    run_id: RUN_ID,
    filename: "暮色信号-v1.wav",
    relative_path: "mock/暮色信号-v1.wav",
    sha256: "b".repeat(64),
    mime_type: "audio/wav",
    size_bytes: 48_044,
    duration_seconds: 3,
    provider: pairedComparison ? "Mureka" : "隔离试听夹具",
    provider_job_id: null,
    origin: pairedComparison ? "generated_api" : "manual_import",
    generation_job_id: pairedComparison ? PAIR_JOB_ID : null,
    adapter: pairedComparison ? "mureka_music" : null,
    model_id: pairedComparison ? "music-2.6" : null,
    output_format: pairedComparison ? "mp3_44100_256" : null,
    request_sha256: null,
    codec: "pcm_s16le",
    sample_rate_hz: 8_000,
    channels: 1,
    bitrate_bps: 128_000,
    deterministic_audio_analysis: null,
    quality_assessment: null,
    imported_at: createdAt,
    evaluation: evaluated ? {
      score: evaluationScore,
      favorite: evaluationScore >= 4,
      reason: evaluationScore >= 4
        ? "整体满意，保留副歌和钢琴旋律，结尾可以更从容。"
        : "保留副歌和钢琴旋律，主歌太平，需要更克制。",
      created_at: createdAt,
    } : null,
  };
  const takes = [
    take,
    {
      ...take,
      id: TAKE_ID_2,
      filename: "暮色信号-v2.wav",
      relative_path: "mock/暮色信号-v2.wav",
      sha256: "c".repeat(64),
      evaluation: null,
    },
    {
      ...take,
      id: TAKE_ID_3,
      filename: "暮色信号-v3.wav",
      relative_path: "mock/暮色信号-v3.wav",
      sha256: "d".repeat(64),
      evaluation: null,
    },
  ].slice(0, takeCount);
  const generationJobs = pairedComparison && takeCount === 2 ? [{
    id: PAIR_JOB_ID,
    project_id: PROJECT_ID,
    run_id: RUN_ID,
    source_revision: 1,
    adapter: "mureka_music",
    provider: "mureka",
    model_id: "music-2.6",
    output_format: "mp3_44100_256",
    compiler_version: "mureka-music-intent-v1",
    vocal_status: "forbidden",
    duration_mode: "custom",
    duration_ms: 3_000,
    duration_contract: "provider_inferred_target",
    projection_route: "mureka_music.instrumental",
    request_payload: {},
    payload_sha256: "4".repeat(64),
    request_sha256: "5".repeat(64),
    local_idempotency_key_hash: "6".repeat(64),
    quote: {
      billing_mode: "provider_quota",
      rate_usd_per_minute: null,
      pricing_observed_at: createdAt,
      pricing_source_url: "https://example.invalid/mureka",
      estimated_cost_usd: null,
      max_cost_usd: null,
      max_generation_requests: 1,
      max_paid_outputs: 2,
      quota_statement: "一次任务返回并计费两个版本。",
      expires_at: "2026-08-09T07:00:00Z",
    },
    terms_attested: true,
    status: "VERIFIED",
    provider_song_id: "mureka-task-pair",
    provider_output_ids: ["mureka-output-a", "mureka-output-b"],
    provider_completion_status: "succeeded",
    provider_callback_delivery_status: "CALLBACK_DELIVERY_NOT_USED",
    provider_reported_duration_ms: 3_000,
    take_id: TAKE_ID,
    take_ids: [TAKE_ID, TAKE_ID_2],
    quarantine_path: null,
    quarantine_paths: [],
    error: null,
    created_at: createdAt,
    authorized_at: createdAt,
    submitted_at: createdAt,
    completed_at: createdAt,
  }] : [];
  return {
    schema_version: 11,
    id: PROJECT_ID,
    revision: 1,
    status: "DRAFT",
    generation_status: "VERIFIED",
    created_at: createdAt,
    updated_at: createdAt,
    source,
    source_assets: [],
    runs: [run],
    selected_run_id: RUN_ID,
    generation_jobs: generationJobs,
    takes,
    search_rounds: [],
    audio_evidence: [],
    take_acceptance: [],
    taste_evidence: [],
    take_comparisons: [],
    generation_reconciliations: [],
  };
}

async function installListeningApi(
  page: Page,
  takeCount = 1,
  evaluated = false,
  evaluationScore = 3,
  options: ListeningApiOptions = {},
) {
  const unknownRequests: string[] = [];
  const project = listeningProject(takeCount, evaluated, evaluationScore, Boolean(options.pairedComparison));
  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    if (request.method() === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}`) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
    } else if (request.method() === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/generation/preview`) {
      options.previewBodies?.push(request.postDataJSON() as Record<string, unknown>);
      if (options.previewFailure) {
        await route.fulfill({
          status: 503,
          contentType: "application/json",
          body: JSON.stringify({ detail: { reason: "暂时无法准备本次生成边界" } }),
        });
      } else {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            version: "autonomous-generation-preview-v1",
            project_id: PROJECT_ID,
            run_id: RUN_ID,
            creative_contract_sha256: "a".repeat(64),
            route_decision: {
              version: "generation-route-v2",
              adapter: "mureka_music",
              provider: "mureka",
              model_id: "music-2.6",
              reason: "当前作品需要保留歌词与演唱意图。",
              capability_match: ["歌词与音乐提示分开提交"],
              alternatives_considered: [],
              evidence_version: null,
              candidate_evidence: [],
              search_advisories: [],
              compiler_version: "mureka-music-intent-v1",
              created_at: "2026-08-09T06:00:00Z",
              decision_sha256: "6".repeat(64),
            },
            quote: {
              billing_mode: "provider_quota",
              rate_usd_per_minute: null,
              pricing_observed_at: "2026-08-09T06:00:00Z",
              pricing_source_url: "https://example.invalid/mureka",
              estimated_cost_usd: null,
              max_cost_usd: null,
              max_generation_requests: 1,
              max_paid_outputs: 2,
              quota_statement: "一次任务返回并计费两个版本。",
              expires_at: "2026-08-09T07:00:00Z",
            },
            payload_sha256: "7".repeat(64),
            max_paid_outputs: 2,
            external_requests: 0,
            repository_writes: 0,
          }),
        });
      }
    } else if (request.method() === "GET" && pathname === `/api/amd/runs/${RUN_ID}/recovery`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          version: "run-recovery-v1",
          project_id: PROJECT_ID,
          run_id: RUN_ID,
          status: "SUCCEEDED",
          category: takeCount > 0 ? "ready_to_listen" : "ready_to_generate",
          primary_action: takeCount > 0 ? "listen" : "generate",
          can_resume: false,
          can_create_corrective_revision: true,
          active_child_run_id: null,
          summary: takeCount > 0 ? "已选成功版可以试听。" : "已选成功版可以生成。",
          effect_boundary: "只读恢复判定。",
          quality_review: null,
          credential_reads: 0,
          repository_writes: 0,
          external_requests: 0,
        }),
      });
    } else if (request.method() === "GET" && pathname === `/api/amd/projects/${PROJECT_ID}/media-health`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "READY",
          project_id: PROJECT_ID,
          checked_at: "2026-08-09T06:00:00Z",
          checksum_verification: "FULL",
          entries: project.takes.map((take) => ({
            asset_id: take.id,
            asset_type: "take",
            filename: take.filename,
            status: "READY",
            reason: "文件可读",
            expected_size_bytes: 48_044,
            observed_size_bytes: 48_044,
            checksum_verified: true,
          })),
          ready_count: project.takes.length,
          degraded_count: 0,
        }),
      });
    } else if (request.method() === "GET" && evaluated && pathname === `/api/amd/takes/${TAKE_ID}/feedback-proposal`) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          version: "take-feedback-proposal-v1",
          proposal_sha256: "e".repeat(64),
          project_id: PROJECT_ID,
          run_id: RUN_ID,
          take_id: TAKE_ID,
          take_sha256: "b".repeat(64),
          take_snapshot_sha256: "f".repeat(64),
          evaluation: project.takes[0].evaluation,
          evaluation_sha256: "1".repeat(64),
          source_binding_sha256: "2".repeat(64),
          vocal_status: "forbidden",
          confirmed_user_observation: project.takes[0].evaluation?.reason,
          attribution_boundary: "USER_OBSERVATION_ONLY",
          unresolved_cause_dimensions: ["arrangement"],
          experiments: [{
            id: "dynamic-section-contrast",
            title: "拉开主歌与副歌的动态差",
            mutual_exclusion_group: "next_version_controlled_variable",
            difference_dimension: "dynamic_section_contrast",
            hypothesis: "更清楚的动态层级可能让情绪推进更自然。",
            preserve: ["副歌", "钢琴旋律"],
            change: ["主歌动态", "副歌进入方式"],
            listening_question: "主歌是否更克制，副歌是否更有释放感？",
            evidence_status: "UNVERIFIED_HYPOTHESIS",
            causal_claim_confirmed: false,
          }],
          selection_rule: "EXACTLY_ONE_EXPERIMENT_REQUIRED",
          effect_boundary: "只读建议，不生成音乐。",
          credential_reads: 0,
          repository_writes: 0,
          external_requests: 0,
          music_generation_authorized: false,
        }),
      });
    } else if (request.method() === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/generation/confirm` && options.confirmationBodies) {
      options.confirmationBodies.push(request.postDataJSON() as Record<string, unknown>);
      await route.fulfill({ status: 202, contentType: "application/json", body: "{}" });
    } else if (request.method() === "POST" && pathname === `/api/amd/projects/${PROJECT_ID}/take-comparisons` && options.comparisonBodies) {
      const body = request.postDataJSON() as Record<string, unknown>;
      options.comparisonBodies.push(body);
      if (options.comparisonFailure) {
        await route.fulfill({
          status: 409,
          contentType: "application/json",
          body: JSON.stringify({ detail: { reason: "这两个版本的任务边界刚刚发生变化" } }),
        });
      } else {
        const selectedTakeId = String(body.selected_take_id);
        await route.fulfill({
          status: 201,
          contentType: "application/json",
          body: JSON.stringify({
            version: "take-comparison-v1",
            id: "comparison-evidence-1",
            project_id: PROJECT_ID,
            run_id: RUN_ID,
            candidates: project.takes.map((take) => ({
              take_id: take.id,
              run_id: RUN_ID,
              sha256: take.sha256,
              provider: take.provider,
              generation_job_id: PAIR_JOB_ID,
              adapter: "mureka_music",
              model_id: "music-2.6",
            })),
            selected_take_id: selectedTakeId,
            preferred_over_take_id: selectedTakeId === TAKE_ID ? TAKE_ID_2 : TAKE_ID,
            reason: String(body.reason),
            source: "user_pairwise",
            preference_boundary: "PAIRWISE_CONTEXT_ONLY",
            selection_sha256: "8".repeat(64),
            created_at: "2026-08-09T06:30:00Z",
            record_sha256: "9".repeat(64),
          }),
        });
      }
    } else if (request.method() === "GET" && [TAKE_ID, TAKE_ID_2, TAKE_ID_3].some((takeId) => pathname === `/api/amd/takes/${takeId}/audio`)) {
      await route.fulfill({ status: 200, contentType: "audio/wav", body: silentWav() });
    } else {
      unknownRequests.push(`${request.method()} ${pathname}`);
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
    }
  });
  return unknownRequests;
}

test("Start listening focuses the active audio, calls play, and reflects playback state", async ({ page }) => {
  await page.addInitScript(() => {
    const scope = window as unknown as { __audioPlayCalls: number };
    scope.__audioPlayCalls = 0;
    HTMLMediaElement.prototype.play = function play() {
      scope.__audioPlayCalls += 1;
      this.dispatchEvent(new Event("play"));
      return Promise.resolve();
    };
  });
  const unknownRequests = await installListeningApi(page);
  await page.goto(`/project/${PROJECT_ID}`);

  const player = page.getByLabel("试听 暮色信号-v1.wav", { exact: true });
  await page.getByRole("button", { name: "开始试听", exact: true }).click();

  await expect(player).toBeFocused();
  await expect(page.getByRole("button", { name: "正在播放", exact: true })).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { __audioPlayCalls: number }).__audioPlayCalls)).toBe(1);
  await player.evaluate((element) => element.dispatchEvent(new Event("pause")));
  await expect(page.getByRole("button", { name: "开始试听", exact: true })).toBeVisible();
  expect(unknownRequests).toEqual([]);
});

test("rejected scripted playback keeps the focused player and download fallback", async ({ page }) => {
  await page.addInitScript(() => {
    const scope = window as unknown as { __audioPlayCalls: number };
    scope.__audioPlayCalls = 0;
    HTMLMediaElement.prototype.play = function play() {
      scope.__audioPlayCalls += 1;
      return Promise.reject(new DOMException("Playback denied", "NotAllowedError"));
    };
  });
  const unknownRequests = await installListeningApi(page);
  await page.goto(`/project/${PROJECT_ID}`);

  const player = page.getByLabel("试听 暮色信号-v1.wav", { exact: true });
  await page.getByRole("button", { name: "开始试听", exact: true }).click();

  await expect(player).toBeFocused();
  await expect(page.getByRole("button", { name: "查看播放器", exact: true })).toBeVisible();
  await expect(page.getByText("浏览器没有自动播放。播放器与原始文件下载入口已经打开。", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "下载原始音频 ↓", exact: true })).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { __audioPlayCalls: number }).__audioPlayCalls)).toBe(1);
  expect(unknownRequests).toEqual([]);
});

test("switching takes pauses the old audio before the new version is reviewed", async ({ page }) => {
  await page.addInitScript(() => {
    const scope = window as unknown as { __pausedTakeIds: string[] };
    scope.__pausedTakeIds = [];
    HTMLMediaElement.prototype.play = function play() {
      this.dataset.mockPlaying = "true";
      Object.defineProperty(this, "paused", { configurable: true, get: () => false });
      this.dispatchEvent(new Event("play"));
      return Promise.resolve();
    };
    HTMLMediaElement.prototype.pause = function pause() {
      if (this.dataset.mockPlaying === "true") {
        scope.__pausedTakeIds.push(this.dataset.takeId ?? "unknown");
        delete this.dataset.mockPlaying;
        Object.defineProperty(this, "paused", { configurable: true, get: () => true });
        this.dispatchEvent(new Event("pause"));
      }
    };
  });
  const unknownRequests = await installListeningApi(page, 2);
  await page.goto(`/project/${PROJECT_ID}`);

  await expect(page.locator(".take-comparison-panel")).toHaveCount(0);
  await page.getByRole("button", { name: "开始试听", exact: true }).click();
  await page.getByRole("tab", { name: /^版本 B/ }).click();

  await expect(page.getByRole("button", { name: "开始试听", exact: true })).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { __pausedTakeIds: string[] }).__pausedTakeIds)).toContain(TAKE_ID);

  await page.getByRole("button", { name: "开始试听", exact: true }).click();
  await expect(page.getByLabel("试听 暮色信号-v2.wav", { exact: true })).toBeFocused();
  expect(unknownRequests).toEqual([]);
});

test("a verified two-output job records one context-local A B comparison in job order", async ({ page }) => {
  const comparisonBodies: Array<Record<string, unknown>> = [];
  const unknownRequests = await installListeningApi(page, 2, false, 3, {
    pairedComparison: true,
    comparisonBodies,
  });
  await page.goto(`/project/${PROJECT_ID}`);

  const comparison = page.locator(".take-comparison-panel");
  await expect(comparison.getByRole("heading", { name: "比较这次任务返回的两个版本", exact: true })).toBeVisible();
  await expect(comparison.getByText("这条证据只属于当前两个音频，不会自动变成全局偏好。", { exact: false })).toBeVisible();
  const save = comparison.getByRole("button", { name: "保存本次比较", exact: true });
  await expect(save).toBeDisabled();
  await comparison.getByRole("radio", { name: /^版本 B/ }).check();
  await comparison.getByRole("textbox", { name: "本次比较原因", exact: true }).fill("版本 B 的副歌更有释放感，同时保留了钢琴旋律。");
  await expect(save).toBeEnabled();
  await save.click();

  await expect.poll(() => comparisonBodies.length).toBe(1);
  expect(comparisonBodies[0]).toEqual({
    candidate_take_ids: [TAKE_ID, TAKE_ID_2],
    selected_take_id: TAKE_ID_2,
    reason: "版本 B 的副歌更有释放感，同时保留了钢琴旋律。",
  });
  await expect(comparison.getByText("已记录本次比较", { exact: true })).toBeVisible();
  await expect(comparison.getByRole("button")).toHaveCount(0);
  expect(unknownRequests).toEqual([]);
});

test("comparison failure keeps one nearby retry action and records no success", async ({ page }) => {
  const comparisonBodies: Array<Record<string, unknown>> = [];
  const unknownRequests = await installListeningApi(page, 2, false, 3, {
    pairedComparison: true,
    comparisonFailure: true,
    comparisonBodies,
  });
  await page.goto(`/project/${PROJECT_ID}`);

  const comparison = page.locator(".take-comparison-panel");
  await comparison.getByRole("radio", { name: /^版本 A/ }).check();
  await comparison.getByRole("textbox", { name: "本次比较原因", exact: true }).fill("版本 A 的主歌更克制。 ");
  await comparison.getByRole("button", { name: "保存本次比较", exact: true }).click();
  await expect(comparison.getByRole("alert")).toContainText("任务边界刚刚发生变化");
  const retry = comparison.getByRole("button", { name: "重试保存本次比较", exact: true });
  await expect(retry).toBeVisible();
  await retry.click();
  await expect.poll(() => comparisonBodies.length).toBe(2);
  await expect(comparison.getByText("已记录本次比较", { exact: true })).toHaveCount(0);
  expect(unknownRequests).toEqual([]);
});

test("version A B C tabs keep roving focus and keyboard selection semantics", async ({ page }) => {
  const unknownRequests = await installListeningApi(page, 3);
  await page.goto(`/project/${PROJECT_ID}`);

  const versionA = page.getByRole("tab", { name: /^版本 A/ });
  const versionB = page.getByRole("tab", { name: /^版本 B/ });
  const versionC = page.getByRole("tab", { name: /^版本 C/ });
  await expect(versionA).toHaveAttribute("aria-selected", "true");
  await versionA.focus();
  await versionA.press("ArrowRight");
  await expect(versionB).toBeFocused();
  await expect(versionB).toHaveAttribute("aria-selected", "true");
  await versionB.press("End");
  await expect(versionC).toBeFocused();
  await expect(versionC).toHaveAttribute("aria-selected", "true");
  await versionC.press("Home");
  await expect(versionA).toBeFocused();
  await expect(versionA).toHaveAttribute("aria-selected", "true");
  expect(unknownRequests).toEqual([]);
});

test("feedback textarea stays labeled and usable without horizontal overflow on desktop and mobile", async ({ page }) => {
  const unknownRequests = await installListeningApi(page);
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto(`/project/${PROJECT_ID}`);

  const feedback = page.getByRole("textbox", { name: "暮色信号-v1.wav 评价理由", exact: true });
  await expect(feedback).toBeVisible();
  await expect(feedback).toHaveAttribute("rows", "3");
  await expect(page.getByText("保留什么，哪里要改", { exact: true }).first()).toBeVisible();

  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: width === 390 ? 844 : 900 });
    const dimensions = await page.evaluate(() => ({
      clientWidth: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
    }));
    expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
    await expect(feedback).toBeVisible();
  }
  expect(unknownRequests).toEqual([]);
});

test("generation state exposes only the actual confirmation action", async ({ page }) => {
  const unknownRequests = await installListeningApi(page, 0);
  await page.goto(`/project/${PROJECT_ID}`);

  await expect(page.getByText("本次一次任务会返回并计费 2 个版本。", { exact: true })).toBeVisible();
  await expect(page.locator("#project-next-step .primary-action")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "查看生成确认", exact: true })).toHaveCount(0);
  await expect(page.locator("#panel-generation .generation-confirmation-card .primary-action")).toHaveCount(1);
  await expect(page.getByRole("button", { name: "确认并生成音乐", exact: true })).toBeVisible();
  expect(unknownRequests).toEqual([]);
});

test("zero-effect preview binds the first paid confirmation to route payload and two outputs", async ({ page }) => {
  const previewBodies: Array<Record<string, unknown>> = [];
  const confirmationBodies: Array<Record<string, unknown>> = [];
  const unknownRequests = await installListeningApi(page, 0, false, 3, { previewBodies, confirmationBodies });
  await page.goto(`/project/${PROJECT_ID}`);

  await expect(page.getByText("本次路线和提交内容已在本地固定；准备过程没有联系音乐服务，也没有改动项目。", { exact: true })).toBeVisible();
  await expect(page.getByText("本次一次任务会返回并计费 2 个版本。", { exact: true })).toBeVisible();
  await expect.poll(() => previewBodies.length).toBeGreaterThanOrEqual(1);
  for (const body of previewBodies) {
    expect(body).toEqual({
      run_id: RUN_ID,
      expected_creative_contract_sha256: "a".repeat(64),
    });
  }

  await page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ }).check();
  await page.getByRole("button", { name: "确认并生成音乐", exact: true }).click();
  await expect.poll(() => confirmationBodies.length).toBe(1);
  expect(confirmationBodies[0]).toMatchObject({
    expected_payload_sha256: "7".repeat(64),
    expected_route_decision_sha256: "6".repeat(64),
    expected_max_paid_outputs: 2,
  });
  expect(unknownRequests).toEqual([]);
});

test("preview failure offers only retry and cannot submit a paid request", async ({ page }) => {
  const previewBodies: Array<Record<string, unknown>> = [];
  const confirmationBodies: Array<Record<string, unknown>> = [];
  const unknownRequests = await installListeningApi(page, 0, false, 3, {
    previewFailure: true,
    previewBodies,
    confirmationBodies,
  });
  await page.goto(`/project/${PROJECT_ID}`);

  await expect(page.getByRole("button", { name: "重新准备", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "确认并生成音乐", exact: true })).toHaveCount(0);
  await expect(page.getByRole("checkbox", { name: /我确认提交的歌词、图片、文档和声音素材/ })).toHaveCount(0);
  const attemptsBeforeRetry = previewBodies.length;
  await page.getByRole("button", { name: "重新准备", exact: true }).click();
  await expect.poll(() => previewBodies.length).toBeGreaterThan(attemptsBeforeRetry);
  expect(confirmationBodies).toEqual([]);
  expect(unknownRequests).toEqual([]);
});

test("saved feedback uses custom instruction first and keeps Agent suggestions collapsed", async ({ page }) => {
  const unknownRequests = await installListeningApi(page, 1, true);
  await page.goto(`/project/${PROJECT_ID}`);

  await expect(page.locator("#project-next-step .primary-action")).toHaveCount(0);
  await expect(page.getByText("反馈已保存", { exact: true })).toBeVisible();
  const instruction = page.getByRole("textbox", { name: "暮色信号-v1.wav 下一版要求", exact: true });
  await expect(instruction).toHaveValue("保留副歌和钢琴旋律，主歌太平，需要更克制。");
  await expect(instruction).toHaveAttribute("rows", "3");
  const suggestions = page.locator("details.feedback-alternatives");
  await expect(suggestions).not.toHaveAttribute("open", "");
  await expect(suggestions.getByText("拉开主歌与副歌的动态差", { exact: true })).toBeHidden();
  await suggestions.locator("summary").click();
  await suggestions.getByText("拉开主歌与副歌的动态差", { exact: true }).click();
  await expect(instruction).toHaveValue("保留副歌、钢琴旋律；下一版调整主歌动态、副歌进入方式。");
  await expect(page.getByRole("button", { name: "按这段要求生成下一版方案", exact: true })).toBeEnabled();
  expect(unknownRequests).toEqual([]);
});

test("a high score still offers optional refinement without expanding the page by default", async ({ page }) => {
  const unknownRequests = await installListeningApi(page, 1, true, 5);
  await page.goto(`/project/${PROJECT_ID}`);

  const refinement = page.locator("details.take-feedback-disclosure");
  await expect(refinement.getByText("继续微调这个版本", { exact: true })).toBeVisible();
  await expect(refinement).not.toHaveAttribute("open", "");
  await expect(page.getByRole("textbox", { name: "暮色信号-v1.wav 下一版要求", exact: true })).toHaveCount(0);
  await refinement.locator("summary").click();
  await expect(page.getByRole("textbox", { name: "暮色信号-v1.wav 下一版要求", exact: true })).toBeVisible();
  expect(unknownRequests).toEqual([]);
});
