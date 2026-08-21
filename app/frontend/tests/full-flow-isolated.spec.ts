import type { APIResponse, Page, Request as PlaywrightRequest } from "@playwright/test";
import { expect, test } from "@playwright/test";

const mutationsEnabled = process.env.AMD_E2E_ALLOW_MUTATIONS === "1";
const isolatedRuntimeEnabled = process.env.AMD_E2E_ISOLATED_RUNTIME === "1";

type JsonObject = Record<string, unknown>;

type ProviderBoundaryAudit = {
  browserExternalRequests: string[];
  mutationRequests: Array<{ method: string; pathname: string; body: unknown }>;
  projectionRequests: number;
  generationExecuteRequests: number;
  deepSeekPreflightRequests: number;
  visionAnalysisRequests: number;
  providerVerificationRequests: number;
};

function shortToneWav(seconds = 3): Buffer {
  const sampleRate = 16_000;
  const sampleCount = sampleRate * seconds;
  const bytesPerSample = 2;
  const dataSize = sampleCount * bytesPerSample;
  const wav = Buffer.alloc(44 + dataSize);

  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + dataSize, 4);
  wav.write("WAVE", 8);
  wav.write("fmt ", 12);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24);
  wav.writeUInt32LE(sampleRate * bytesPerSample, 28);
  wav.writeUInt16LE(bytesPerSample, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(dataSize, 40);

  for (let index = 0; index < sampleCount; index += 1) {
    const elapsed = index / sampleRate;
    const fade = Math.min(1, elapsed / 0.04, (seconds - elapsed) / 0.08);
    const fundamental = Math.sin(2 * Math.PI * 220 * elapsed);
    const overtone = 0.24 * Math.sin(2 * Math.PI * 330 * elapsed);
    const sample = Math.max(-1, Math.min(1, (fundamental + overtone) * 0.18 * fade));
    wav.writeInt16LE(Math.round(sample * 32_767), 44 + index * bytesPerSample);
  }

  return wav;
}

function jsonBody(request: PlaywrightRequest): unknown {
  const contentType = request.headers()["content-type"] ?? "";
  if (!contentType.includes("application/json")) return null;
  try {
    return request.postDataJSON();
  } catch {
    return null;
  }
}

function installProviderBoundaryAudit(page: Page): ProviderBoundaryAudit {
  const audit: ProviderBoundaryAudit = {
    browserExternalRequests: [],
    mutationRequests: [],
    projectionRequests: 0,
    generationExecuteRequests: 0,
    deepSeekPreflightRequests: 0,
    visionAnalysisRequests: 0,
    providerVerificationRequests: 0,
  };

  page.on("request", (request) => {
    const url = new URL(request.url());
    const pathname = url.pathname;
    const method = request.method();
    const isLoopback = ["127.0.0.1", "localhost", "::1"].includes(url.hostname);

    if (["http:", "https:"].includes(url.protocol) && !isLoopback) {
      audit.browserExternalRequests.push(`${method} ${url.origin}${pathname}`);
    }
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method) && pathname.startsWith("/api/amd/")) {
      audit.mutationRequests.push({ method, pathname, body: jsonBody(request) });
    }
    if (method === "POST" && pathname.endsWith("/generation-projection")) audit.projectionRequests += 1;
    if (method === "POST" && /\/generation-jobs\/[^/]+\/execute$/.test(pathname)) audit.generationExecuteRequests += 1;
    if (method === "POST" && pathname.endsWith("/runs/preflight")) audit.deepSeekPreflightRequests += 1;
    if (method === "POST" && /\/sources\/[^/]+\/analysis$/.test(pathname)) audit.visionAnalysisRequests += 1;
    if (method === "POST" && /\/providers\/(eleven_music|minimax_music)\/verify$/.test(pathname)) {
      audit.providerVerificationRequests += 1;
    }
  });

  return audit;
}

async function responseJson(response: APIResponse): Promise<JsonObject> {
  expect(response.ok(), `Expected ${response.url()} to succeed, got ${response.status()}`).toBeTruthy();
  return await response.json() as JsonObject;
}

test("isolated product flow: idea + TXT -> heuristic direction -> zero-call projection/job -> WAV Range playback -> review", async ({ page, request }) => {
  test.skip(
    !mutationsEnabled || !isolatedRuntimeEnabled,
    "This test owns real local mutations. Run only with AMD_E2E_ALLOW_MUTATIONS=1 and AMD_E2E_ISOLATED_RUNTIME=1 against temporary frontend/backend processes and temporary data directories.",
  );

  const audit = installProviderBoundaryAudit(page);

  // This is a hard fail-safe in addition to the environment guard: an isolated
  // backend must start empty, so a misrouted formal runtime is rejected before
  // the first write.
  const initialProjectsResponse = await request.get("/api/amd/projects");
  const initialProjects = await responseJson(initialProjectsResponse);
  expect(initialProjects).toEqual([]);

  const healthResponse = await request.get("/api/amd/health");
  const health = await responseJson(healthResponse);
  expect((health.components as JsonObject).repository).toBe("READY");

  await page.goto("/");
  await expect(page.getByRole("heading", { name: /从一句话开始/ })).toBeVisible();

  await page.getByLabel("描述你的音乐想法").fill(
    "做一首三十秒的纯器乐作品：雨停之后，机械脉冲里慢慢露出一束克制的暖光。",
  );
  await page.locator(".source-file-picker input[type=file]").setInputFiles({
    name: "m1-creative-source.txt",
    mimeType: "text/plain",
    buffer: Buffer.from(
      "创意依据：空间先保持冷和空，最后三分之一才出现温度；不要持续堆叠，不要模仿任何现有作品。",
      "utf8",
    ),
  });
  await expect(page.getByText("m1-creative-source.txt", { exact: true })).toBeVisible();

  await page.locator("details.creation-options > summary").click();
  await page.getByRole("button", { name: /器乐作品/ }).click();
  await page.getByLabel("时长 / 秒", { exact: true }).fill("30");

  const createProjectResponse = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && new URL(response.url()).pathname === "/api/amd/projects"
  ));
  const uploadSourceResponse = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && /\/api\/amd\/projects\/[^/]+\/sources$/.test(new URL(response.url()).pathname)
  ));
  await Promise.all([
    page.waitForURL(/\/project\/[^/?]+/),
    page.getByRole("button", { name: "开始创作", exact: true }).click(),
  ]);
  expect((await createProjectResponse).ok()).toBeTruthy();
  expect((await uploadSourceResponse).ok()).toBeTruthy();

  const projectId = new URL(page.url()).pathname.split("/").filter(Boolean).at(-1)!;
  expect(projectId).toBeTruthy();
  await expect(page.locator("details.source-library-disclosure > summary")).toContainText("m1-creative-source.txt");

  await page.locator("details.project-command-more > summary", { hasText: "其他方式" }).click();
  const runStartedResponse = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && new URL(response.url()).pathname === `/api/amd/projects/${projectId}/runs`
  ));
  await page.getByRole("button", { name: "运行本地参照方案", exact: true }).click();
  const queuedRun = await (await runStartedResponse).json() as JsonObject;
  expect(queuedRun.engine).toBe("heuristic");

  await expect(
    page.getByRole("heading", { name: "这份方案值得进入音乐生成吗？", exact: true }),
  ).toBeVisible({ timeout: 30_000 });

  const directedProject = await responseJson(await request.get(`/api/amd/projects/${projectId}`));
  const directedRuns = directedProject.runs as JsonObject[];
  expect(directedRuns).toHaveLength(1);
  const completedRun = directedRuns[0];
  expect(completedRun.engine).toBe("heuristic");
  expect(completedRun.status).toBe("SUCCEEDED");
  expect((completedRun.usage as JsonObject).requests).toBe(0);
  expect(completedRun.stage_attempts).toEqual([]);
  expect((completedRun.trace as JsonObject[]).every((step) => (
    step.engine === "transparent-heuristic-baseline"
  ))).toBe(true);

  const sourceAssets = directedProject.source_assets as JsonObject[];
  expect(sourceAssets).toHaveLength(1);
  expect(sourceAssets[0]).toMatchObject({
    filename: "m1-creative-source.txt",
    kind: "text",
    analysis_status: "READY_TEXT",
    semantic_analysis: null,
  });

  await page.getByLabel("选择理由", { exact: true }).fill(
    "结构先冷后暖，暖意出现得足够晚，而且没有把文字材料逐项照搬。",
  );
  const selectionResponse = page.waitForResponse((response) => (
    response.request().method() === "PUT"
    && new URL(response.url()).pathname === `/api/amd/projects/${projectId}/selection`
  ));
  await page.getByRole("button", { name: "选择这个方案", exact: true }).click();
  expect((await selectionResponse).ok()).toBeTruthy();
  await expect(page.getByRole("heading", { name: "下一步，选择模型并生成第一版", exact: true })).toBeVisible();

  await page.getByRole("button", { name: "进入生成", exact: true }).click();
  await expect(page.getByRole("tab", { name: "试听与修改", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("radio", { name: /music_v2/ })).toBeChecked();

  await page.locator(".generation-preflight .attestation-check input[type=checkbox]").check();
  const projectionResponsePromise = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && new URL(response.url()).pathname === `/api/amd/projects/${projectId}/generation-projection`
  ));
  const generationJobResponsePromise = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && new URL(response.url()).pathname === `/api/amd/projects/${projectId}/generation-jobs`
  ));
  await page.getByRole("button", { name: "创建零费用预检", exact: true }).click();

  const projectionResponse = await projectionResponsePromise;
  const jobResponse = await generationJobResponsePromise;
  expect(projectionResponse.ok()).toBeTruthy();
  expect(jobResponse.status()).toBe(201);
  const projection = await projectionResponse.json() as JsonObject;
  const job = await jobResponse.json() as JsonObject;
  const providerProjection = projection.projection as JsonObject;
  const projectionJobRequest = jobResponse.request().postDataJSON() as JsonObject;

  expect(projection.version).toBe("generation-projection-preview-v1");
  expect(providerProjection).toMatchObject({
    projection_mode: "EXACT_LOCAL_PREVIEW",
    adapter: "eleven_music",
    provider: "elevenlabs",
    model_id: "music_v2",
    credential_reads: 0,
    repository_writes: 0,
    external_requests: 0,
  });
  expect(job).toMatchObject({
    adapter: "eleven_music",
    provider: "elevenlabs",
    model_id: "music_v2",
    status: "AWAITING_AUTHORIZATION",
    authorized_at: null,
    submitted_at: null,
    provider_song_id: null,
    take_id: null,
  });
  expect(job.input_brief_sha256).toBe(projection.input_brief_sha256);
  expect(job.intent_sha256).toBe(projection.intent_sha256);
  expect(job.payload_sha256).toBe(providerProjection.payload_sha256);
  expect(job.request_payload).toEqual(providerProjection.payload);
  expect(projectionJobRequest).toMatchObject({
    expected_input_brief_sha256: projection.input_brief_sha256,
    expected_intent_sha256: projection.intent_sha256,
    expected_payload_sha256: providerProjection.payload_sha256,
    terms_attested: true,
  });
  await expect(page.getByText("预检完成，尚未花费", { exact: true })).toBeVisible();

  // Deliberately do not authorize or execute the provider job. Importing a
  // locally synthesized WAV exercises the downstream product without crossing
  // a paid/external boundary.
  await page.locator("details.take-import-disclosure > summary").click();
  await page.getByLabel("来源平台", { exact: true }).fill("M1 隔离本地合成器");
  await page.getByLabel("音频文件", { exact: true }).setInputFiles({
    name: "m1-local-tone.wav",
    mimeType: "audio/wav",
    buffer: shortToneWav(),
  });
  const takeResponsePromise = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && new URL(response.url()).pathname === `/api/amd/projects/${projectId}/takes`
  ));
  await page.getByRole("button", { name: "导入并建立追溯", exact: true }).click();
  const takeResponse = await takeResponsePromise;
  expect(takeResponse.ok()).toBeTruthy();
  const take = await takeResponse.json() as JsonObject;
  const takeId = String(take.id);

  await expect(page.getByText("m1-local-tone.wav", { exact: true })).toBeVisible();
  await expect(page.getByText("FILE VERIFIED NOW", { exact: true })).toBeVisible();
  const audio = page.getByLabel("试听 m1-local-tone.wav", { exact: true });
  await expect(audio).toBeVisible();

  const audioSrc = await audio.getAttribute("src");
  expect(audioSrc).toBeTruthy();
  const rangeResult = await page.evaluate(async (src) => {
    const response = await fetch(src, { headers: { Range: "bytes=0-255" } });
    const bytes = await response.arrayBuffer();
    return {
      status: response.status,
      acceptRanges: response.headers.get("accept-ranges"),
      contentRange: response.headers.get("content-range"),
      byteLength: bytes.byteLength,
    };
  }, audioSrc!);
  expect(rangeResult).toEqual({
    status: 206,
    acceptRanges: "bytes",
    contentRange: expect.stringMatching(/^bytes 0-255\/\d+$/),
    byteLength: 256,
  });

  const playbackState = await audio.evaluate(async (element) => {
    const player = element as HTMLAudioElement;
    player.muted = true;
    await player.play();
    return { paused: player.paused, readyState: player.readyState };
  });
  expect(playbackState.paused).toBe(false);
  expect(playbackState.readyState).toBeGreaterThanOrEqual(2);

  const reviewDisclosure = page.locator("details.take-review-disclosure");
  await expect(reviewDisclosure.getByText("按作品需求逐项评审", { exact: true })).toBeVisible();
  await reviewDisclosure.locator("summary").click();
  await expect(reviewDisclosure.getByText("FOUR-LAYER ACCEPTANCE / 四层验收", { exact: true })).toBeVisible();

  const scoreInput = page.getByLabel("m1-local-tone.wav 评分", { exact: true });
  await scoreInput.focus();
  await scoreInput.press("ArrowRight");
  await expect(scoreInput).toHaveValue("4");
  const aestheticReason = "暖意出现得克制，音色关系清楚；真实作品还需要更丰富的结尾呼吸。";
  await page.getByLabel("m1-local-tone.wav 评价理由", { exact: true }).fill(aestheticReason);
  const evaluationResponsePromise = page.waitForResponse((response) => (
    response.request().method() === "POST"
    && new URL(response.url()).pathname === `/api/amd/takes/${takeId}/evaluation`
  ));
  await page.getByRole("button", { name: "记录感受", exact: true }).click();
  const evaluationResponse = await evaluationResponsePromise;
  expect(evaluationResponse.ok()).toBeTruthy();
  const evaluatedTake = await evaluationResponse.json() as JsonObject;
  expect((evaluatedTake.evaluation as JsonObject).reason).toBe(aestheticReason);
  expect((evaluatedTake.evaluation as JsonObject).score).toBe(4);

  const finalProject = await responseJson(await request.get(`/api/amd/projects/${projectId}`));
  const finalJob = (finalProject.generation_jobs as JsonObject[]).find((item) => item.id === job.id)!;
  const finalTake = (finalProject.takes as JsonObject[]).find((item) => item.id === takeId)!;
  expect(finalJob).toMatchObject({
    status: "AWAITING_AUTHORIZATION",
    authorized_at: null,
    submitted_at: null,
    completed_at: null,
    provider_song_id: null,
    take_id: null,
  });
  expect(finalTake).toMatchObject({
    origin: "manual_import",
    generation_job_id: null,
    filename: "m1-local-tone.wav",
  });
  expect((finalTake.evaluation as JsonObject).reason).toBe(aestheticReason);
  expect((finalProject.taste_evidence as JsonObject[]).some((item) => (
    item.evidence_type === "take_evaluation" && item.reason === aestheticReason
  ))).toBe(true);

  const mutationContract = audit.mutationRequests.map(({ method, pathname }) => `${method} ${pathname}`);
  expect(mutationContract).toEqual([
    "POST /api/amd/projects",
    `POST /api/amd/projects/${projectId}/sources`,
    `POST /api/amd/projects/${projectId}/runs`,
    `PUT /api/amd/projects/${projectId}/selection`,
    `POST /api/amd/projects/${projectId}/generation-projection`,
    `POST /api/amd/projects/${projectId}/generation-jobs`,
    `POST /api/amd/projects/${projectId}/takes`,
    `POST /api/amd/takes/${takeId}/evaluation`,
  ]);
  expect(audit.projectionRequests).toBe(1);
  expect(audit.generationExecuteRequests).toBe(0);
  expect(audit.deepSeekPreflightRequests).toBe(0);
  expect(audit.visionAnalysisRequests).toBe(0);
  expect(audit.providerVerificationRequests).toBe(0);
  expect(audit.browserExternalRequests).toEqual([]);
});
