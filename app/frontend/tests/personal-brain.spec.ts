import { expect, test } from "@playwright/test";

const source = {
  evidence_id: "take-evaluation:take-1",
  evidence_kind: "take_evaluation",
  project_id: "project-1",
  project_title: "潮汐以后",
  take_id: "take-1",
  reason: "副歌有记忆点，但全曲太平，情绪不够饱满",
  score: 3,
  favorite: false,
  created_at: "2026-08-10T00:00:00Z",
};

function profile(status: "ACTIVE" | "MUTED" | "EVIDENCE_ONLY" = "ACTIVE") {
  return {
    version: "personal-taste-profile-v1",
    generated_at: "2026-08-10T01:00:00Z",
    eligible_project_count: 3,
    eligible_evidence_count: 3,
    excluded_evidence_count: 1,
    active_signal_count: status === "ACTIVE" ? 1 : 0,
    signals: [{
      id: "dynamic-contrast-v1",
      dimension: "dynamic_arc",
      title: "关键段落需要更明显的起伏",
      statement: "保留克制段落，但让关键转折出现可感知的能量变化。",
      status,
      confidence: "MEDIUM",
      evidence_count: 3,
      project_count: 3,
      sources: [source],
      applied_to_new_runs: status === "ACTIVE",
      control_reason: null,
      boundary: "只依据多个真实项目中的重复试听理由。",
    }, {
      id: "memorable-chorus-v1",
      dimension: "melodic_memory",
      title: "副歌的记忆点值得保留",
      statement: "这还是单个作品里的观察，不会自动改变新作品。",
      status: "EVIDENCE_ONLY",
      confidence: "LOW",
      evidence_count: 1,
      project_count: 1,
      sources: [source],
      applied_to_new_runs: false,
      control_reason: null,
      boundary: "单项目证据不会自动带入创作。",
    }],
    boundary: "测试、物理指标和文字 Critic 不参与审美推断。",
  };
}

test("shows bounded taste memory and lets the user mute it without loading projects", async ({ page }) => {
  let projectRequests = 0;
  let updateBody: Record<string, unknown> | null = null;
  await page.route("**/api/amd/projects", async (route) => {
    projectRequests += 1;
    await route.fulfill({ json: [] });
  });
  await page.route("**/api/amd/brain/profile", (route) => route.fulfill({ json: profile() }));
  await page.route("**/api/amd/brain/signals/dynamic-contrast-v1", async (route) => {
    updateBody = route.request().postDataJSON();
    await route.fulfill({ json: profile("MUTED") });
  });

  await page.goto("/brain");
  await expect(page.getByRole("heading", { name: /我正在理解.*什么更像你/ })).toBeVisible();
  await expect(page.getByText("3 个作品 · 3 条理由")).toBeVisible();
  await expect(page.getByText("还只是观察")).toBeVisible();
  await page.getByRole("button", { name: "暂不带入创作" }).click();
  await expect(page.getByText("已由你停用")).toBeVisible();
  expect(updateBody).toMatchObject({ enabled: false });
  expect(projectRequests).toBe(0);
});

test("personal brain remains readable at mobile width", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/amd/brain/profile", (route) => route.fulfill({ json: profile() }));
  await page.goto("/brain");

  await expect(page.getByText("关键段落需要更明显的起伏")).toBeVisible();
  const metrics = await page.evaluate(() => ({ width: document.documentElement.scrollWidth, viewport: window.innerWidth }));
  expect(metrics.width).toBeLessThanOrEqual(metrics.viewport);
});
