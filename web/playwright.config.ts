import { defineConfig, devices } from '@playwright/test'

const PORT = 5199
const LIVE_URL = process.env.LIVE_URL ?? 'http://127.0.0.1:8000'

export default defineConfig({
  testDir: 'e2e',
  fullyParallel: true,
  reporter: 'list',
  use: { trace: 'retain-on-failure' },
  projects: [
    {
      name: 'mocked',
      testIgnore: 'live.spec.ts',
      use: { ...devices['Desktop Chrome'], baseURL: `http://127.0.0.1:${PORT}` },
    },
    {
      name: 'live',
      testMatch: 'live.spec.ts',
      use: { ...devices['Desktop Chrome'], baseURL: LIVE_URL },
    },
  ],
  webServer: {
    command: `npm run dev -- --host 127.0.0.1 --port ${PORT} --strictPort`,
    url: `http://127.0.0.1:${PORT}`,
    reuseExistingServer: !process.env.CI,
  },
})
