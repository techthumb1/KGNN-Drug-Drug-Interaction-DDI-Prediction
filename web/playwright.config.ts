import { defineConfig, devices } from "@playwright/test";
import path from "node:path";
export default defineConfig({
  testDir: "./e2e",
  timeout: 180000,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8000",
    trace: "retain-on-failure",
    launchOptions: {
      executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
    },
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command:
      ".venv/bin/python -m uvicorn workbench.api:app --host 127.0.0.1 --port 8000",
    cwd: path.resolve(import.meta.dirname, ".."),
    url: "http://127.0.0.1:8000/api/v1/health",
    reuseExistingServer: !process.env.CI,
    timeout: 60000,
  },
});
