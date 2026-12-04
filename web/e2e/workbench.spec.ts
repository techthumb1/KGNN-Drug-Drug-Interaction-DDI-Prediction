import { test, expect } from "@playwright/test";

test("empty state, example selection and validation", async ({ page }) => {
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: /Follow the evidence/ }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "simvastatin + clarithromycin", exact: true })
    .click();
  await expect(page.getByLabel("First medication")).toHaveValue("simvastatin");
  await expect(page.getByLabel("Second medication")).toHaveValue(
    "clarithromycin",
  );
  await page.route("**/api/v1/investigations", (route) =>
    route.fulfill({
      status: 422,
      contentType: "application/json",
      body: JSON.stringify({
        detail: { message: "Both names resolve to the same ingredient." },
      }),
    }),
  );
  await page.getByLabel("Second medication").fill("simvastatin");
  await page.getByRole("button", { name: "Investigate pair →" }).click();
  await expect(page.getByRole("alert")).toContainText("same ingredient");
});

test("responsive layout fits a narrow viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/workbench");
  await expect(page.getByRole("link", { name: "BioKG graph explorer" })).toHaveAttribute("href", "/#index-mode");
  await expect(page.getByLabel("First medication")).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("live pair retrieves linked evidence and exports its snapshot", async ({
  page,
}) => {
  test.skip(
    process.env.WORKBENCH_LIVE_E2E !== "1",
    "Opt-in live upstream integration check",
  );
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page
    .getByRole("button", { name: "simvastatin + clarithromycin", exact: true })
    .click();
  await page.getByRole("button", { name: "Investigate pair →" }).click();
  await expect(
    page.getByRole("heading", { name: "Evidence connections" }),
  ).toBeVisible({ timeout: 150000 });
  await expect(
    page.getByRole("heading", { name: "Source coverage" }),
  ).toBeVisible();
  await expect(page.locator(".evidence").first()).toBeVisible();
  expect(await page.locator(".molecule img").count()).toBe(2);
  await expect
    .poll(
      () =>
        page
          .locator(".molecule img")
          .evaluateAll((images) =>
            images.every(
              (image) =>
                (image as HTMLImageElement).complete &&
                (image as HTMLImageElement).naturalWidth > 0,
            ),
          ),
      { timeout: 60000 },
    )
    .toBe(true);
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export evidence JSON ↓" }).click();
  expect((await downloaded).suggestedFilename()).toMatch(
    /^investigation-.*\.json$/,
  );
  await page.locator(".graph-panel summary").click();
  await page.locator(".relations button").first().click();
  await expect(
    page.getByRole("button", { name: "Show all evidence" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Show all evidence" }).click();
  await page.locator(".graph-panel summary").click();
  await page
    .locator(".graph-panel")
    .screenshot({ path: "test-results/workbench-evidence-graph.png" });
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: "test-results/workbench-overview.png" });
  await page.screenshot({
    path: "test-results/workbench-live-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "test-results/workbench-live-mobile.png",
    fullPage: true,
  });
  expect(errors).toEqual([]);
});

 test("medication suggestions use the catalog", async ({page}) => {
 await page.route("**/drugs/search?*", route => route.fulfill({json:{drugs:[{name:"simvastatin"}]}}));
 await page.goto("/workbench");
 await page.getByLabel("First medication").fill("simva");
 await expect(page.locator("#drug-a-names option")).toHaveAttribute("value","simvastatin");
 });

