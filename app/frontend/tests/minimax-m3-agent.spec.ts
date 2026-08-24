import { expect, test } from "@playwright/test";

function agentProvider(provider: "minimax_m3" | "deepseek", configured: boolean) {
  return {
    provider,
    configured,
    runtime_status: configured ? "CONFIGURED_UNVERIFIED" : "NOT_CONFIGURED",
    model: provider === "minimax_m3" ? "MiniMax-M3" : "deepseek-v4-flash",
    base_url: provider === "minimax_m3" ? "https://api.minimaxi.com/anthropic" : "https://api.deepseek.com",
    storage: "macos_keychain",
    last_verified_at: null,
    subscription_tier: null,
    subscription_status: null,
    available_credits: null,
    verification_boundary: null,
  };
}

test("settings presents MiniMax-M3 as the primary creative model and saves its separate key", async ({ page }) => {
  let minimaxConfigured = false;
  let savedBody: unknown = null;

  await page.route("**/api/amd/**", async (route) => {
    const request = route.request();
    const pathname = new URL(request.url()).pathname;
    if (pathname === "/api/amd/providers" && request.method() === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify([
          agentProvider("minimax_m3", minimaxConfigured),
          agentProvider("deepseek", true),
        ]),
      });
      return;
    }
    if (pathname.startsWith("/api/amd/providers/minimax_m3/credential") && request.method() === "PUT") {
      savedBody = request.postDataJSON();
      minimaxConfigured = true;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(agentProvider("minimax_m3", true)),
      });
      return;
    }
    await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ detail: "not mocked" }) });
  });

  await page.goto("/settings");
  const primary = page.locator("#creative-agent-primary");
  const fallback = page.locator("#creative-agent-fallback");
  await expect(primary).toContainText("主模型 · MiniMax-M3");
  await expect(primary).toContainText("等待配置");
  await expect(fallback).toContainText("备用模型 · DeepSeek");
  await expect(fallback).toContainText("已配置");

  await primary.getByPlaceholder("粘贴 MiniMax API Key").fill("minimax-test-key-123456");
  await primary.getByRole("button", { name: "保存", exact: true }).click();

  await expect.poll(() => savedBody).toEqual({ api_key: "minimax-test-key-123456" });
  await expect(primary).toContainText("已配置");
  await expect(page.getByText("已保存到本机钥匙串。下一次创作会按主模型与备用模型自动运行。")).toBeVisible();
});
