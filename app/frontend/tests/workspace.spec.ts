import { expect, test } from "@playwright/test";

const mutationsEnabled = process.env.AMD_E2E_ALLOW_MUTATIONS === "1"
  && process.env.AMD_E2E_ISOLATED_BACKEND === "1";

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

function tinyPng(): Buffer {
  return Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
    "base64",
  );
}

test("creative decision to physical take and evidence", async ({ page, request }) => {
  test.skip(
    !mutationsEnabled,
    "This legacy full-flow test writes projects, runs, takes, and evaluations. It requires AMD_E2E_ALLOW_MUTATIONS=1 and AMD_E2E_ISOLATED_BACKEND=1.",
  );
  const consoleErrors: string[] = [];
  let evaluationPostCount = 0;
  let mutationRequestCount = 0;
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("request", (outgoing) => {
    if (outgoing.method() === "POST" && outgoing.url().endsWith("/evaluation")) evaluationPostCount += 1;
    if (["POST", "PUT", "PATCH", "DELETE"].includes(outgoing.method())) mutationRequestCount += 1;
  });

  const healthResponse = page.waitForResponse(
    (response) => response.url().includes("/api/amd/health") && response.status() === 200,
    { timeout: 15_000 },
  );
  await page.goto("/");
  await healthResponse;
  await expect(page.getByLabel("系统能力状态")).toContainText("READY", { timeout: 15_000 });
  await expect(page.getByLabel("系统能力状态")).toContainText("ELEVEN_MUSIC_");

  await page.getByRole("button", { name: /影视配乐/ }).click();
  await page.getByLabel("项目名", { exact: true }).fill(`E2E Music Decision ${Date.now()}`);
  await page
    .getByLabel("想表达什么、解决什么，或从什么材料出发", { exact: true })
    .fill("巨大工业空间里，一个人从冷噪声中辨认出迟到的温暖信号");
  await page.getByLabel("具体目标", { exact: true }).fill("短片器乐配乐");
  await page.getByLabel("时长 / 秒", { exact: true }).fill("90");
  await page.getByLabel("关键词 可选，用逗号分隔", { exact: true }).fill("孤独，工业，克制，希望");
  await page.locator(".source-upload-fieldset input[type=file]").setInputFiles([
    {
      name: "story-source.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("旧广播站在工业噪声里收到一次迟到但温暖的信号。", "utf-8"),
    },
    {
      name: "visual-source.png",
      mimeType: "image/png",
      buffer: tinyPng(),
    },
  ]);
  await page.getByLabel(/给 Agent 的补充说明/).fill("保留情绪转折，不需要照搬文字叙事顺序。");
  await Promise.all([
    page.waitForURL(/\/project\//),
    page.getByRole("button", { name: "进入创作空间" }).click(),
  ]);
  const projectId = new URL(page.url()).pathname.split("/").filter(Boolean).at(-1)!;
  await expect(page.getByRole("heading", { name: /材料不是命令/ })).toBeVisible();
  await expect(page.getByText("story-source.txt", { exact: true })).toBeVisible();
  await expect(page.getByText("visual-source.png", { exact: true })).toBeVisible();
  await expect(page.getByText("文字已提取", { exact: true })).toBeVisible();
  await expect(page.getByText("等待视觉 / 多模态分析", { exact: true })).toBeVisible();

  const mutationsBeforeModelLab = mutationRequestCount;
  const modelsTab = page.getByRole("tab", { name: "模型实验室" });
  await modelsTab.click();
  await expect(page.getByRole("heading", { name: "先看模型真正会收到什么" })).toBeVisible();
  await expect(modelsTab).toHaveAttribute("tabindex", "0");
  await modelsTab.press("ArrowRight");
  const generationTab = page.getByRole("tab", { name: "生成交接" });
  await expect(generationTab).toBeFocused();
  await expect(generationTab).toHaveAttribute("aria-selected", "true");
  await generationTab.press("ArrowLeft");
  await expect(modelsTab).toBeFocused();
  await expect(modelsTab).toHaveAttribute("aria-selected", "true");
  await expect(page.getByLabel("模型实验室影响边界")).toContainText("外部请求 · 0 生成任务 · 0 费用");
  await expect(page.getByText("文字已在本地提取", { exact: true })).toBeVisible();
  await expect(page.getByText("只有原始图片", { exact: true })).toBeVisible();
  await expect(page.getByText("不直接上传给音乐生成模型", { exact: true })).toHaveCount(2);
  const labEleven = page.getByRole("radio", { name: /ELEVEN MUSIC[\s\S]*music_v2/ });
  const labMinimax = page.getByRole("radio", { name: /MINIMAX MUSIC[\s\S]*music-3\.0/ });
  await expect(labEleven).toBeChecked();
  await expect(page.locator(".model-passport-sheet")).toContainText("composition-plan");
  await expect(page.locator(".provider-projection-grid")).toContainText("完整歌词");
  await labMinimax.check();
  await expect(page.locator(".model-passport-sheet")).toContainText("text-lyrics");
  await expect(page.locator(".provider-projection-grid")).toContainText("精确秒数");
  await expect(page.getByText("它会生成，不会替你听评", { exact: true })).toBeVisible();
  await page.locator(".passport-details summary").click();
  await expect(page.getByText("参考音频翻唱", { exact: true })).toBeVisible();
  for (const width of [1280, 1024, 768]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(page.locator(".model-signal-source")).toBeVisible();
    await expect(page.locator(".model-signal-brief")).toBeVisible();
    await expect(page.locator(".model-signal-provider")).toBeVisible();
    await expect(page.locator(".model-passport-sheet")).toBeVisible();
    const dimensions = await page.evaluate(() => ({
      clientWidth: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
    }));
    expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
  }
  await page.setViewportSize({ width: 1280, height: 900 });
  expect(mutationRequestCount).toBe(mutationsBeforeModelLab);
  await page.getByRole("tab", { name: "创作蓝图" }).click();

  await page.getByRole("button", { name: "运行规则基线" }).click();
  await expect(page.getByRole("button", { name: /heuristic SUCCEEDED/ })).toBeVisible();
  await expect(page.getByText("Cinematic Score / Experimental Electronic", { exact: true })).toBeVisible();

  const health = await request.get("/api/amd/health");
  const healthBody = await health.json();
  if (healthBody.components.credential === "MISSING") {
    await page.getByRole("button", { name: "查看 DeepSeek 运行预检" }).click();
    await expect(page.getByRole("heading", { name: "先看清这次 Agent 会做什么，再决定是否启动" })).toBeVisible();
    await expect(page.locator(".run-preflight-sheet")).toBeFocused();
    await expect(page.getByText("暂不可执行", { exact: true })).toBeVisible();
    await expect(page.getByText("CREDENTIAL_MISSING", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: /确认并启动/ })).toBeDisabled();
    await page.getByRole("button", { name: "关闭预检" }).click();
    await expect(page.getByRole("button", { name: "查看 DeepSeek 运行预检" })).toBeFocused();
  }

  await page
    .getByPlaceholder("写下为什么；没有理由就不会形成审美记忆")
    .fill("动态由结构推进，温暖信号出现得足够晚，而且没有把工业空间写成持续轰鸣。");
  await page.getByRole("button", { name: "选择此方向" }).click();
  await expect(page.getByText("这是当前选定方向", { exact: true })).toBeVisible();

  await page.getByRole("tab", { name: "生成交接" }).click();
  await expect(page.getByText("2 MODELS + MANUAL", { exact: true })).toBeVisible();
  const elevenModel = page.getByRole("radio", { name: /music_v2/ });
  const minimaxModel = page.getByRole("radio", { name: /music-3\.0/ });
  await expect(elevenModel).toBeChecked();
  await expect(minimaxModel).not.toBeChecked();
  await expect(page.getByRole("radio", { name: /music-cover/ })).toHaveCount(0);
  await minimaxModel.check();
  await expect(page.getByRole("heading", { name: "Agent 给出结构目标，模型决定最终时长" })).toBeVisible();
  await expect(page.getByText("¥1 / 首", { exact: true })).toBeVisible();
  await expect(page.getByText(/不是 30 秒预览，也不承诺精确/)).toBeVisible();
  await elevenModel.check();
  await expect(page.getByRole("heading", { name: "先决定作品时长，再预检与单次授权" })).toBeVisible();
  const agentDuration = page.getByRole("radio", { name: /Agent 推荐完整作品/ });
  const validationDuration = page.getByRole("radio", { name: /30 秒链路验证/ });
  const agentDurationCard = page.locator("label.duration-mode", { hasText: "Agent 推荐完整作品" });
  const validationDurationCard = page.locator("label.duration-mode", { hasText: "30 秒链路验证" });
  await expect(agentDuration).toBeChecked();
  await validationDurationCard.click();
  await expect(validationDuration).toBeChecked();
  await expect(page.getByText("链路验证，不作为完整成品", { exact: true })).toBeVisible();
  await expect(page.getByLabel("本地授权上限（USD）")).toHaveValue("0.075");
  await agentDurationCard.click();
  await expect(agentDuration).toBeChecked();
  const exportHref = await page.getByRole("link", { name: "导出 Markdown" }).getAttribute("href");
  expect(exportHref).not.toBeNull();
  const exported = await request.get(exportHref!);
  expect(exported.ok()).toBeTruthy();
  expect(await exported.text()).toContain("This export did not submit to an external platform");

  await page.getByLabel("来源平台", { exact: true }).fill("E2E 本地人工导回");
  await page.getByLabel("音频文件").setInputFiles({
    name: "e2e-silence.wav",
    mimeType: "audio/wav",
    buffer: silentWav(),
  });
  const firstTakeResponse = page.waitForResponse(
    (response) => response.request().method() === "POST" && response.url().endsWith("/takes"),
  );
  await page.getByRole("button", { name: "导入并建立追溯" }).click();
  const importedFirstTake = await firstTakeResponse;
  expect(importedFirstTake.ok()).toBeTruthy();
  expect((await importedFirstTake.json()).filename).toBe("e2e-silence.wav");
  await page.getByLabel("来源平台", { exact: true }).fill("E2E 本地人工导回 B");
  await page.getByLabel("音频文件").setInputFiles({
    name: "e2e-silence-b.wav",
    mimeType: "audio/wav",
    buffer: silentWav(2),
  });
  const secondTakeResponse = page.waitForResponse(
    (response) => response.request().method() === "POST" && response.url().endsWith("/takes"),
  );
  await page.getByRole("button", { name: "导入并建立追溯" }).click();
  const importedSecondTake = await secondTakeResponse;
  expect(importedSecondTake.ok()).toBeTruthy();
  expect((await importedSecondTake.json()).filename).toBe("e2e-silence-b.wav");
  await expect(page.getByText("LISTEN & REVIEW / 2", { exact: true })).toBeVisible();

  const takeTabs = page.locator(".take-selector [role=tab]");
  await expect(takeTabs).toHaveCount(2);
  const firstTakeTab = takeTabs.nth(0);
  const secondTakeTab = takeTabs.nth(1);
  await expect(firstTakeTab).toContainText("e2e-silence.wav");
  await expect(firstTakeTab).toHaveAttribute("aria-selected", "true");
  await firstTakeTab.press("ArrowRight");
  await expect(secondTakeTab).toHaveAttribute("aria-selected", "true");
  await expect(secondTakeTab).toContainText("e2e-silence-b.wav");
  await secondTakeTab.press("Home");
  await expect(firstTakeTab).toHaveAttribute("aria-selected", "true");

  for (const width of [1280, 1024, 768]) {
    await page.setViewportSize({ width, height: 900 });
    const dimensions = await page.evaluate(() => ({
      clientWidth: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
    }));
    expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
  }
  await page.setViewportSize({ width: 1280, height: 900 });

  const evaluationReason = page.getByRole("textbox", { name: "e2e-silence.wav 评价理由", exact: true });
  await evaluationReason.fill("只验证文件闭环，不把静音测试件解释为审美偏好。");
  const evaluationResponse = page.waitForResponse(
    (response) => response.request().method() === "POST" && response.url().endsWith("/evaluation"),
  );
  await page.getByRole("button", { name: "记录感受", exact: true }).click();
  const savedEvaluation = await evaluationResponse;
  expect(savedEvaluation.ok()).toBeTruthy();
  expect((await savedEvaluation.json()).evaluation.reason).toBe("只验证文件闭环，不把静音测试件解释为审美偏好。");
  expect(evaluationPostCount).toBe(1);
  await page.getByRole("tab", { name: "详情" }).click();
  await expect(page.getByText("TASTE EVIDENCE / 2", { exact: true })).toBeVisible();
  await expect(page.getByText("只验证文件闭环，不把静音测试件解释为审美偏好。", { exact: false })).toBeVisible();
  await expect(page.getByRole("heading", { name: "保留当前方向，另建一个优化版本" })).toBeVisible();
  await expect(page.getByLabel(/补充优化意图/)).toBeVisible();
  await expect(page.getByRole("button", { name: "开始优化" })).toBeVisible();
  await expect(page.getByText("正常情况下点击一次即可建立独立优化版本；系统会在内部完成文字运行预检。不会覆盖当前版本，也不会调用音乐生成模型。", { exact: true })).toBeVisible();

  const projectResponse = await request.get(`/api/amd/projects/${projectId}`);
  const projectSnapshot = await projectResponse.json();
  const parentRun = projectSnapshot.runs.find((item: { id: string }) => item.id === projectSnapshot.selected_run_id);
  expect(parentRun).toBeTruthy();
  const revisionRun = {
    ...parentRun,
    id: "e2e-revision-run-v2",
    parent_run_id: parentRun.id,
    revision_number: 2,
    revision_reason: "保留工业空间的克制感，让希望出现得更清楚。",
    revision_context_sha256: "a".repeat(64),
    engine: "deepseek",
    model: "deepseek-v4-flash",
    status: "RUNNING",
    current_stage: "music_director",
    started_at: new Date().toISOString(),
    completed_at: null,
    usage: { requests: 1, input_tokens: 320, output_tokens: 0, total_tokens: 320, latency_ms: 0, estimated_cost_usd: null },
  };
  let revisionRequestBody: Record<string, unknown> | null = null;
  const revisionPreflight = {
    version: "direction-run-preflight-v1",
    preflight_id: "b".repeat(64),
    project_id: projectId,
    source_revision: parentRun.source_revision,
    run_purpose: "critic_refinement",
    parent_run_id: parentRun.id,
    active_source_ids: parentRun.source_asset_snapshot.map((item: { id: string }) => item.id),
    engine: "deepseek",
    engine_version: "deepseek-chat-completions-v4",
    model: "deepseek-v4-flash",
    runtime_status: "TEST_RUNNER",
    execution_available: true,
    task_graph: parentRun.task_graph,
    planned_stages: parentRun.planned_stages,
    work_order: parentRun.work_order,
    work_order_sha256: "c".repeat(64),
    budget_policy: parentRun.budget_policy,
    compiled_at: new Date().toISOString(),
    expires_at: new Date(Date.now() + 15 * 60_000).toISOString(),
    effect_boundary: "零外部调用优化预检；没有创建 Run，也没有调用音乐生成 Provider。",
  };
  await page.route(`**/api/amd/projects/${projectId}`, async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const response = await route.fetch();
    const body = await response.json();
    await route.fulfill({
      response,
      json: { ...body, runs: [...body.runs.filter((item: { id: string }) => item.id !== revisionRun.id), revisionRun] },
    });
  });
  await page.route(`**/api/amd/projects/${projectId}/runs/${parentRun.id}/revisions`, async (route) => {
    revisionRequestBody = route.request().postDataJSON();
    await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify(revisionRun) });
  });
  await page.route(`**/api/amd/projects/${projectId}/runs/${parentRun.id}/revisions/preflight`, async (route) => {
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(revisionPreflight) });
  });
  await page.getByLabel(/补充优化意图/).fill("保留工业空间的克制感，让希望出现得更清楚。");
  await page.getByRole("button", { name: "开始优化" }).click();
  await expect(page.locator(".run-preflight-sheet")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "V1 → V2" })).toBeVisible();
  await expect(page.locator(".run-ribbon button", { hasText: "V2" })).toHaveClass(/active/);
  expect(revisionRequestBody).toEqual({
    engine: "deepseek",
    instruction: "保留工业空间的克制感，让希望出现得更清楚。",
    preflight: {
      preflight_id: revisionPreflight.preflight_id,
      source_revision: revisionPreflight.source_revision,
      compiled_at: revisionPreflight.compiled_at,
      work_order_sha256: revisionPreflight.work_order_sha256,
    },
  });

  const failedAt = new Date().toISOString();
  const failedUsage = { requests: 1, input_tokens: 120, output_tokens: 80, total_tokens: 200, latency_ms: 700, estimated_cost_usd: null };
  Object.assign(revisionRun, {
    status: "FAILED",
    current_stage: "composer",
    completed_at: failedAt,
    usage: { requests: 4, input_tokens: 480, output_tokens: 320, total_tokens: 800, latency_ms: 2800, estimated_cost_usd: null },
    trace: [
      { sequence: 1, name: "Creative Analyst", stage_key: "creative_analyst", status: "SUCCEEDED", engine: "deepseek", engine_version: "test", input_summary: "brief", output_summary: "brief ready", started_at: failedAt, completed_at: failedAt },
      { sequence: 2, name: "Music Director", stage_key: "music_director", status: "SUCCEEDED", engine: "deepseek", engine_version: "test", input_summary: "direction", output_summary: "direction ready", started_at: failedAt, completed_at: failedAt },
      { sequence: 3, name: "Composer", stage_key: "composer", status: "FAILED", engine: "deepseek", engine_version: "test", input_summary: "arrangement", output_summary: "ValidationError", started_at: failedAt, completed_at: failedAt },
      { sequence: 4, name: "Composer · Structure Repair", stage_key: "composer", status: "FAILED", engine: "deepseek", engine_version: "test", input_summary: "repair", output_summary: "ValidationError", started_at: failedAt, completed_at: failedAt },
    ],
    stage_attempts: [
      { id: "attempt-composer-1", run_id: revisionRun.id, stage_key: "composer", ordinal: 1, status: "FAILED", started_at: failedAt, response_received_at: failedAt, completed_at: failedAt, provider: "deepseek", model: "deepseek-v4-flash", provider_request_id: null, finish_reason: null, response_character_count: 20, response_sha256: "d".repeat(64), usage: failedUsage, usage_completeness: "COMPLETE", error_code: "STRUCTURED_OUTPUT_INVALID", error_class: "ValidationError", retryable: true, safe_message: "结构输出不符合合同", repair_of_attempt_id: null },
      { id: "attempt-composer-2", run_id: revisionRun.id, stage_key: "composer", ordinal: 2, status: "FAILED", started_at: failedAt, response_received_at: failedAt, completed_at: failedAt, provider: "deepseek", model: "deepseek-v4-flash", provider_request_id: null, finish_reason: null, response_character_count: 20, response_sha256: "e".repeat(64), usage: failedUsage, usage_completeness: "COMPLETE", error_code: "STRUCTURED_OUTPUT_INVALID", error_class: "ValidationError", retryable: true, safe_message: "结构修复仍不符合合同", repair_of_attempt_id: "attempt-composer-1" },
    ],
    error: { code: "AGENT_STAGE_FAILED", stage: "composer", message: "结构输出不符合合同", retryable: true },
  });
  await page.reload();
  await page.locator(".run-ribbon button", { hasText: "V2" }).click();
  await page.getByRole("tab", { name: "详情" }).click();
  await expect(page.locator('[data-stage-key="composer"]')).toHaveAttribute("data-status", "FAILED");
  await expect(page.locator('[data-stage-key="sound_designer"]')).toHaveAttribute("data-status", "QUEUED");

  const criticTrace = parentRun.trace.find((step: { stage_key: string | null }) => step.stage_key === "critic");
  if (!criticTrace) throw new Error("heuristic fixture must expose a Critic trace");
  Object.assign(revisionRun, {
    status: "SUCCEEDED",
    current_stage: null,
    outputs: { ...parentRun.outputs, sound_plan: null },
    trace: parentRun.trace,
    stage_attempts: [{ id: "attempt-critic-1", run_id: revisionRun.id, stage_key: "critic", ordinal: 1, status: "SUCCEEDED", started_at: failedAt, response_received_at: failedAt, completed_at: failedAt, provider: "deepseek", model: "deepseek-v4-flash", provider_request_id: null, finish_reason: "stop", response_character_count: 200, response_sha256: "f".repeat(64), usage: failedUsage, usage_completeness: "COMPLETE", error_code: null, error_class: null, retryable: false, safe_message: null, repair_of_attempt_id: null }],
    error: null,
  });
  await page.reload();
  await page.locator(".run-ribbon button", { hasText: "V2" }).click();
  await expect(page.getByRole("heading", { name: "运行已经结束，但结果数据不完整" })).toBeVisible();
  await expect(page.getByRole("button", { name: "取消运行" })).toHaveCount(0);
  await expect(page.locator('[data-stage-key="critic"]')).toHaveAttribute("data-status", "NEEDS_REVIEW");
  await page.locator(".run-ribbon button", { hasText: "V1" }).first().click();
  await expect(page.getByText("这是当前选定方向", { exact: true })).toBeVisible();
  expect(consoleErrors).toEqual([]);
});

test("workspace has no horizontal overflow at 768px", async ({ page }) => {
  await page.setViewportSize({ width: 768, height: 900 });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /不替你套一个音乐模板/ })).toBeVisible();
  const dimensions = await page.evaluate(() => ({
    clientWidth: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }));
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);

  await page.goto("/settings");
  await expect(page.getByRole("heading", { name: "你只负责填密钥" })).toBeVisible();
  await expect(page.getByText("deepseek-v4-flash", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Eleven Music", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "MiniMax Music", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Mureka", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "SunoAPI.org（第三方）", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Stable Audio", exact: true })).toBeVisible();
  await expect(page.getByLabel("Token Plan Subscription Key")).toBeVisible();
  await expect(page.getByLabel("SunoAPI.org API Key")).toBeVisible();
  await expect(page.getByRole("button", { name: "验证连接" })).toHaveCount(5);
  const settingsDimensions = await page.evaluate(() => ({
    clientWidth: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }));
  expect(settingsDimensions.scrollWidth).toBeLessThanOrEqual(settingsDimensions.clientWidth);
});

test("historical open-vocal baseline is handed back to Agent instead of the user", async ({ page }) => {
  test.skip(
    !mutationsEnabled,
    "This legacy full-flow test creates a project and run. It requires AMD_E2E_ALLOW_MUTATIONS=1 and AMD_E2E_ISOLATED_BACKEND=1.",
  );
  await page.goto("/");
  await expect(page.getByLabel("系统能力状态")).toContainText("CONFIGURED_UNVERIFIED", { timeout: 15_000 });
  await expect(page.getByLabel("系统能力状态")).toContainText("ELEVEN_MUSIC_");

  await page.getByLabel("项目名", { exact: true }).fill(`[系统验收] 开放人声未决 ${Date.now()}`);
  await page
    .getByLabel("想表达什么、解决什么，或从什么材料出发", { exact: true })
    .fill("从一个断续节奏和一句未完成的话开始寻找作品形态，暂时不决定是否需要人声");
  await Promise.all([
    page.waitForURL(/\/project\//),
    page.getByRole("button", { name: "进入创作空间" }).click(),
  ]);

  await page.getByRole("button", { name: "运行规则基线" }).click();
  await expect(page.getByRole("button", { name: /heuristic SUCCEEDED/ })).toBeVisible();
  await page
    .getByPlaceholder("写下为什么；没有理由就不会形成审美记忆")
    .fill("先保留人声是否进入的决策，不把未决状态偷换成纯器乐。 ");
  await page.getByRole("button", { name: "选择此方向" }).click();
  await page.getByRole("tab", { name: "生成交接" }).click();

  await expect(page.getByText("这份旧方案的人声决策没有收口", { exact: true })).toBeVisible();
  await expect(page.getByText(/你不需要手动选择/)).toBeVisible();
  await expect(page.getByRole("button", { name: "让 Agent 自动完成决定" })).toBeVisible();
  await expect(page.getByText(/确认并生成音乐/)).toHaveCount(0);
});
