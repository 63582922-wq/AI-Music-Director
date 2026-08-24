import type { Page, Request as PlaywrightRequest } from "@playwright/test";
import { expect, test } from "@playwright/test";

type RuntimeStatus = "CONFIGURED_UNVERIFIED" | "CREDENTIAL_VERIFIED" | "NOT_CONFIGURED";

function provider(
  id: "deepseek" | "mureka_music" | "stable_audio" | "sunoapi_org",
  runtimeStatus: RuntimeStatus,
) {
  const configured = runtimeStatus !== "NOT_CONFIGURED";
  return {
    provider: id,
    configured,
    runtime_status: runtimeStatus,
    model: id === "deepseek" ? "deepseek-v4-flash" : id === "mureka_music" ? "music-2.6" : id === "stable_audio" ? "stable-audio-3" : "V5",
    base_url: "https://provider.invalid",
    storage: "macos_keychain",
    last_verified_at: runtimeStatus === "CREDENTIAL_VERIFIED" ? "2026-08-09T06:00:00Z" : null,
    subscription_tier: null,
    subscription_status: null,
    available_credits: null,
    verification_boundary: null,
  };
}

function emptyProject(id = "new-project") {
  return {
    schema_version: 11,
    id,
    revision: 1,
    status: "DRAFT",
    generation_status: "NOT_STARTED",
    created_at: "2026-08-09T06:00:00Z",
    updated_at: "2026-08-09T06:00:00Z",
    source: {
      title: "雨后信号",
      inspiration: "雨停以后，一束克制的暖光慢慢出现",
      creation_mode: "undecided",
      intent: "自由音乐创作",
      keywords: [],
      style_tags: [],
      target_duration_seconds: 180,
      vocals: "undecided",
      lyrics_language: "中文",
      lyrics_seed: null,
      lyrics_fidelity: "preserve_meaning",
      vocal_direction: null,
      reference_notes: null,
    },
    source_assets: [],
    runs: [],
    selected_run_id: null,
    generation_jobs: [],
    takes: [],
    search_rounds: [],
    audio_evidence: [],
    take_acceptance: [],
    taste_evidence: [],
    generation_reconciliations: [],
  };
}

function preflight(executionAvailable: boolean) {
  return {
    version: "direction-run-preflight-v1",
    preflight_id: "preflight-auto",
    project_id: "new-project",
    source_revision: 1,
    run_purpose: "direction",
    parent_run_id: null,
    active_source_ids: [],
    engine: "deepseek",
    engine_version: "deepseek-agent-engine-v1",
    model: "deepseek-v4-flash",
    runtime_status: executionAvailable ? "CONFIGURED_UNVERIFIED" : "NOT_CONFIGURED",
    execution_available: executionAvailable,
    task_graph: [],
    planned_stages: [],
    work_order: {},
    work_order_sha256: "a".repeat(64),
    budget_policy: {},
    compiled_at: "2026-08-09T06:00:00Z",
    expires_at: "2099-08-09T06:15:00Z",
    effect_boundary: "只形成文字创作方案。",
  };
}

async function installReadOnlyApi(page: Page, providers: unknown[]) {
  await page.route("**/api/amd/**", async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    if (route.request().method() !== "GET") {
      await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "read only" }) });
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
            agent_runtime: "CONFIGURED_UNVERIFIED",
            music_provider_routing: "AUTO_ROUTE_READY",
          },
        }),
      });
      return;
    }
    if (pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(providers) });
      return;
    }
    if (pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      return;
    }
    await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
  });
}

test("home separates local data, Agent, and music readiness without treating saved keys as verified", async ({ page }) => {
  await installReadOnlyApi(page, [
    provider("deepseek", "CONFIGURED_UNVERIFIED"),
    provider("mureka_music", "CONFIGURED_UNVERIFIED"),
  ]);

  await page.goto("/");

  const local = page.locator(".runtime-mark", { hasText: "本地资料" });
  const agent = page.locator(".runtime-mark", { hasText: "创作 Agent" });
  const music = page.locator(".runtime-mark", { hasText: "音乐服务" });
  await expect(local).toHaveAttribute("data-tone", "ready");
  await expect(local).toContainText("资料可用");
  await expect(agent).toHaveAttribute("data-tone", "neutral");
  await expect(agent).toContainText("密钥已保存 · 尚未验证");
  await expect(music).toHaveAttribute("data-tone", "neutral");
  await expect(music).toContainText("1 个密钥已保存 · 尚未验证");
  await expect(page.getByText("本地工作站已连接", { exact: true })).toHaveCount(0);
});

test("settings uses neutral saved-key state and reserves green for verified music connections", async ({ page }) => {
  await installReadOnlyApi(page, [
    provider("deepseek", "CONFIGURED_UNVERIFIED"),
    provider("mureka_music", "CONFIGURED_UNVERIFIED"),
    { ...provider("stable_audio", "CREDENTIAL_VERIFIED"), available_credits: 42 },
  ]);

  await page.goto("/settings");

  const agent = page.locator("#creative-agent");
  await expect(agent.locator(".connection-state")).toHaveAttribute("data-tone", "neutral");
  await expect(agent.locator(".connection-state")).toContainText("密钥已保存 · 尚未验证");
  await expect(agent.getByRole("button", { name: "验证连接", exact: true })).toHaveCount(0);

  const unverifiedMusic = page.locator(".provider-card", { hasText: "Mureka" });
  const verifiedMusic = page.locator(".provider-card", { hasText: "Stable Audio" });
  await expect(unverifiedMusic.locator(".connection-state")).toHaveAttribute("data-tone", "neutral");
  await expect(verifiedMusic.locator(".connection-state")).toHaveAttribute("data-tone", "ready");
  await expect(verifiedMusic.locator(".connection-state")).toContainText("密钥已验证");
  await expect(verifiedMusic.getByText("最近只读验证", { exact: true })).toBeVisible();
  await expect(verifiedMusic.getByText("验证时积分快照", { exact: true })).toBeVisible();
  await expect(verifiedMusic.getByText(/验证于/)).toBeVisible();
  await expect(verifiedMusic.getByText("账户积分", { exact: true })).toHaveCount(0);

  const suno = page.locator(".provider-card", { hasText: "SunoAPI.org" });
  await expect(suno.locator("input[type=password]")).toHaveAttribute("placeholder", "在这里粘贴 API Key");
  await expect(unverifiedMusic.locator("input[type=password]")).toHaveAttribute("placeholder", "••••••••••••••••");
  await suno.locator("details > summary").click();
  await expect(suno).toContainText("第三方服务没有公开回调时如何真实接收结果，仍待首次上线验证");
  await expect(suno).toContainText("首次付费使用 SunoAPI.org 前会再次明确确认");
});

test("settings drops stale green status after an explicit verification rejection", async ({ page }) => {
  let providerReads = 0;
  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname.replace(/^\/api\/amd/, "");
    if (request.method() === "GET" && pathname === "/providers") {
      providerReads += 1;
      await route.fulfill({
        json: [
          provider("deepseek", "CONFIGURED_UNVERIFIED"),
          provider("stable_audio", providerReads === 1 ? "CREDENTIAL_VERIFIED" : "CONFIGURED_UNVERIFIED"),
        ],
      });
      return;
    }
    if (request.method() === "POST" && pathname === "/providers/stable_audio/verify") {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({ detail: { code: "AUTH_REJECTED", reason: "The provider rejected this credential." } }),
      });
      return;
    }
    await route.fulfill({ status: 404, json: { detail: "not mocked" } });
  });

  await page.goto("/settings");
  const stable = page.locator(".provider-card", { hasText: "Stable Audio" });
  await expect(stable.locator(".connection-state")).toContainText("密钥已验证");
  await stable.getByRole("button", { name: "验证连接", exact: true }).click();
  await expect(stable.locator(".connection-state")).toContainText("密钥已保存 · 尚未验证");
  await expect(stable.locator(".error")).toContainText("The provider rejected this credential.");
  expect(providerReads).toBeGreaterThanOrEqual(2);
});

test("one home action creates the project, preflights, starts the Agent, and opens the direction page", async ({ page }) => {
  const mutations: Array<{ method: string; pathname: string; body: unknown }> = [];
  const project = emptyProject();

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    const method = request.method();
    if (method !== "GET") mutations.push({ method, pathname, body: jsonBody(request) });

    if (method === "GET" && pathname === "/api/amd/health") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "READY", components: { repository: "READY" } }) });
    } else if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([provider("deepseek", "CONFIGURED_UNVERIFIED")]) });
    } else if (method === "GET" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
    } else if (method === "POST" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify(project) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/sources") {
      await route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify({ id: "source-1" }) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs/preflight") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(preflight(true)) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs") {
      await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ id: "run-auto" }) });
    } else if (method === "GET" && pathname === "/api/amd/projects/new-project") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
    } else {
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
    }
  });

  await page.goto("/");
  await page.getByLabel("描述你的音乐想法").fill("雨停以后，一束克制的暖光慢慢出现");
  await page.locator(".source-file-picker input[type=file]").setInputFiles({
    name: "创作说明.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("最后三分之一才出现温度。", "utf8"),
  });
  await page.getByRole("button", { name: "开始创作", exact: true }).click();
  await page.waitForURL((url) => url.pathname === "/project/new-project" && url.searchParams.get("run") === "run-auto");

  expect(mutations.map(({ method, pathname }) => `${method} ${pathname}`)).toEqual([
    "POST /api/amd/projects",
    "POST /api/amd/projects/new-project/sources",
    "POST /api/amd/projects/new-project/runs/preflight",
    "POST /api/amd/projects/new-project/runs",
  ]);
  expect(mutations[2].body).toEqual({ engine: "creative_agent" });
  expect(mutations[3].body).toEqual({
    engine: "creative_agent",
    preflight: {
      preflight_id: "preflight-auto",
      source_revision: 1,
      compiled_at: "2026-08-09T06:00:00Z",
      work_order_sha256: "a".repeat(64),
    },
  });
});

test("a partial two-file upload retries only the failed file and continues the same project", async ({ page }) => {
  const project = emptyProject();
  const uploadedFilenames: string[] = [];
  let projectCreates = 0;
  let secondFileFailed = false;
  let preflights = 0;
  let runs = 0;

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    const method = request.method();

    if (method === "GET" && pathname === "/api/amd/health") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "READY", components: { repository: "READY" } }) });
    } else if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([provider("deepseek", "CONFIGURED_UNVERIFIED")]) });
    } else if (method === "GET" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
    } else if (method === "POST" && pathname === "/api/amd/projects") {
      projectCreates += 1;
      await route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify(project) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/sources") {
      const filename = multipartFilename(request);
      uploadedFilenames.push(filename);
      await new Promise((resolve) => setTimeout(resolve, 250));
      if (filename === "second.txt" && !secondFileFailed) {
        secondFileFailed = true;
        await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "第二份材料暂时无法保存" }) });
      } else {
        await route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify({ id: `source-${uploadedFilenames.length}` }) });
      }
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs/preflight") {
      preflights += 1;
      await new Promise((resolve) => setTimeout(resolve, 250));
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(preflight(true)) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs") {
      runs += 1;
      await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ id: "run-after-retry" }) });
    } else if (method === "GET" && pathname === "/api/amd/projects/new-project") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
    } else {
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
    }
  });

  await page.goto("/");
  await page.getByLabel("描述你的音乐想法").fill("两份材料要按顺序加入同一个创作");
  await page.locator(".source-file-picker input[type=file]").setInputFiles([
    { name: "first.txt", mimeType: "text/plain", buffer: Buffer.from("第一份材料", "utf8") },
    { name: "second.txt", mimeType: "text/plain", buffer: Buffer.from("第二份材料", "utf8") },
  ]);

  await page.getByRole("button", { name: "开始创作", exact: true }).click();
  await expect(page.getByRole("button", { name: "正在加入材料…", exact: true })).toBeVisible();
  await expect(page.getByText("第二份材料暂时无法保存", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "继续创作", exact: true })).toBeEnabled();
  expect(projectCreates).toBe(1);
  expect(uploadedFilenames).toEqual(["first.txt", "second.txt"]);
  expect(preflights).toBe(0);
  expect(runs).toBe(0);

  await page.getByRole("button", { name: "继续创作", exact: true }).click();
  await expect(page.getByRole("button", { name: "正在加入材料…", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Agent 正在开始…", exact: true })).toBeVisible();
  await page.waitForURL((url) => url.pathname === "/project/new-project" && url.searchParams.get("run") === "run-after-retry");

  expect(projectCreates).toBe(1);
  expect(uploadedFilenames).toEqual(["first.txt", "second.txt", "second.txt"]);
  expect(preflights).toBe(1);
  expect(runs).toBe(1);
});

test("one start action analyzes uploaded images before the Agent and retries only unfinished visual work", async ({ page }) => {
  const baseProject = emptyProject();
  const uploadedFilenames: string[] = [];
  const analysisAttempts: string[] = [];
  const readyImages = new Set<string>();
  let imageTwoFailed = false;
  let preflights = 0;
  let runs = 0;

  function projectState() {
    const image = (id: string, filename: string) => ({
      id,
      project_id: "new-project",
      filename,
      kind: "image",
      active: true,
      analysis_status: readyImages.has(id) ? "READY_MULTIMODAL" : "NEEDS_MULTIMODAL_ANALYSIS",
      semantic_analysis: readyImages.has(id) ? { content: `视觉证据 ${id}` } : null,
    });
    return {
      ...baseProject,
      revision: 3 + readyImages.size,
      source_assets: [image("image-1", "first.jpg"), image("image-2", "second.jpg")],
    };
  }

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    const method = request.method();

    if (method === "GET" && pathname === "/api/amd/health") {
      await route.fulfill({ status: 200, json: { status: "READY", components: { repository: "READY" } } });
    } else if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, json: [provider("deepseek", "CONFIGURED_UNVERIFIED")] });
    } else if (method === "GET" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, json: [] });
    } else if (method === "POST" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 201, json: baseProject });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/sources") {
      uploadedFilenames.push(multipartFilename(request));
      await route.fulfill({ status: 201, json: { id: `image-${uploadedFilenames.length}` } });
    } else if (method === "GET" && pathname === "/api/amd/projects/new-project") {
      await route.fulfill({ status: 200, json: projectState() });
    } else if (method === "POST" && pathname.match(/^\/api\/amd\/projects\/new-project\/sources\/image-[12]\/analysis$/)) {
      const assetId = pathname.split("/").at(-2)!;
      analysisAttempts.push(assetId);
      const expectedRevision = 3 + readyImages.size;
      expect(jsonBody(request)).toEqual({ expected_revision: expectedRevision });
      await new Promise((resolve) => setTimeout(resolve, 250));
      if (assetId === "image-2" && !imageTwoFailed) {
        imageTwoFailed = true;
        await route.fulfill({ status: 503, json: { detail: { code: "VISION_NETWORK_ERROR", reason: "视觉服务暂时不可达" } } });
      } else {
        readyImages.add(assetId);
        await route.fulfill({ status: 200, json: { id: assetId, analysis_status: "READY_MULTIMODAL" } });
      }
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs/preflight") {
      preflights += 1;
      await route.fulfill({
        status: 200,
        json: { ...preflight(true), source_revision: 5, active_source_ids: ["image-1", "image-2"] },
      });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs") {
      runs += 1;
      await route.fulfill({ status: 202, json: { id: "run-after-vision" } });
    } else {
      await route.fulfill({ status: 404, json: { detail: "not mocked" } });
    }
  });

  await page.goto("/");
  await page.locator(".source-file-picker input[type=file]").setInputFiles([
    { name: "first.jpg", mimeType: "image/jpeg", buffer: Buffer.from("first-image") },
    { name: "second.jpg", mimeType: "image/jpeg", buffer: Buffer.from("second-image") },
  ]);
  await page.getByRole("button", { name: "开始创作", exact: true }).click();
  await expect(page.getByRole("button", { name: "正在理解图片…", exact: true })).toBeVisible();
  await expect(page.getByText(/照片已经安全保存，但视觉理解没有完成/)).toBeVisible();
  await expect(page.getByRole("button", { name: "继续创作", exact: true })).toBeEnabled();
  expect(uploadedFilenames).toEqual(["first.jpg", "second.jpg"]);
  expect(analysisAttempts).toEqual(["image-1", "image-2"]);
  expect(preflights).toBe(0);
  expect(runs).toBe(0);

  await page.getByRole("button", { name: "继续创作", exact: true }).click();
  await expect(page.getByRole("button", { name: "正在理解图片…", exact: true })).toBeVisible();
  await page.waitForURL((url) => url.pathname === "/project/new-project" && url.searchParams.get("run") === "run-after-vision");
  expect(uploadedFilenames).toEqual(["first.jpg", "second.jpg"]);
  expect(analysisAttempts).toEqual(["image-1", "image-2", "image-2"]);
  expect(preflights).toBe(1);
  expect(runs).toBe(1);
});

test("an unavailable Agent preserves the project and opens one explicit recovery step", async ({ page }) => {
  const mutationPaths: string[] = [];
  const project = emptyProject();

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    const method = request.method();
    if (method !== "GET") mutationPaths.push(`${method} ${pathname}`);

    if (method === "GET" && pathname === "/api/amd/health") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "READY", components: { repository: "READY" } }) });
    } else if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([provider("deepseek", "NOT_CONFIGURED")]) });
    } else if (method === "GET" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
    } else if (method === "POST" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify(project) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs/preflight") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(preflight(false)) });
    } else if (method === "GET" && pathname === "/api/amd/projects/new-project") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
    } else {
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
    }
  });

  await page.goto("/");
  await page.getByLabel("描述你的音乐想法").fill("雨停以后，一束克制的暖光慢慢出现");
  await page.getByRole("button", { name: "开始创作", exact: true }).click();
  await page.waitForURL((url) => url.pathname === "/project/new-project" && url.searchParams.get("start") === "unavailable");

  await expect(page.getByRole("heading", { name: "先完成创作 Agent 连接", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "检查 Agent 连接", exact: true })).toHaveAttribute("href", "/settings#creative-agent");
  await expect(page.getByRole("button", { name: "开始创作", exact: true })).toHaveCount(0);
  expect(mutationPaths).toEqual([
    "POST /api/amd/projects",
    "POST /api/amd/projects/new-project/runs/preflight",
  ]);
});

test("Agent start failures expose only a stable safe category and one recovery action", async ({ page }) => {
  const project = emptyProject();
  const mutationPaths: string[] = [];
  const secretReason = "provider connection failed with sk-secret-never-show";

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    const method = request.method();
    if (method !== "GET") mutationPaths.push(`${method} ${pathname}`);

    if (method === "GET" && pathname === "/api/amd/health") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "READY", components: { repository: "READY" } }) });
    } else if (method === "GET" && pathname === "/api/amd/providers") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([provider("deepseek", "CONFIGURED_UNVERIFIED")]) });
    } else if (method === "GET" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
    } else if (method === "POST" && pathname === "/api/amd/projects") {
      await route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify(project) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs/preflight") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(preflight(true)) });
    } else if (method === "POST" && pathname === "/api/amd/projects/new-project/runs") {
      await route.fulfill({
        status: 502,
        contentType: "application/json",
        body: JSON.stringify({ detail: { code: "PROVIDER_CONNECTION_FAILED", reason: secretReason } }),
      });
    } else if (method === "GET" && pathname === "/api/amd/projects/new-project") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(project) });
    } else {
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
    }
  });

  await page.goto("/");
  await page.getByLabel("描述你的音乐想法").fill("连接失败时也要保留这份创作");
  await page.getByRole("button", { name: "开始创作", exact: true }).click();
  await page.waitForURL((url) => url.pathname === "/project/new-project" && url.searchParams.get("start") === "connection");

  await expect(page.getByRole("heading", { name: "创作 Agent 暂时没有响应", exact: true })).toBeVisible();
  await expect(page.getByText("项目已安全保存，这次连接没有得到可确认的启动结果。", { exact: true })).toBeVisible();
  await expect(page.locator("#project-next-step .primary-action")).toHaveCount(1);
  await expect(page.getByRole("button", { name: "重新连接并继续", exact: true })).toBeVisible();
  expect(page.url()).not.toContain(secretReason);
  await expect(page.getByText(secretReason, { exact: false })).toHaveCount(0);
  expect(mutationPaths).toEqual([
    "POST /api/amd/projects",
    "POST /api/amd/projects/new-project/runs/preflight",
    "POST /api/amd/projects/new-project/runs",
  ]);
});

function jsonBody(request: PlaywrightRequest): unknown {
  try {
    return request.postDataJSON();
  } catch {
    return null;
  }
}

function multipartFilename(request: PlaywrightRequest) {
  const match = request.postData()?.match(/filename="([^"]+)"/);
  return match?.[1] ?? "unknown";
}
