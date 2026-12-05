import { defineConfig, devices } from '@playwright/test'

const port = process.env.CHISTO_TEST_PORT ?? '4173'
const baseURL = `http://127.0.0.1:${port}`

export default defineConfig({
  testDir: './tests',
  timeout: 240_000,
  workers: 1,
  use: { baseURL },
  projects: [
    { name: 'desktop-chromium', use: { ...devices['Desktop Chrome'], channel: 'chromium' } },
    { name: 'mobile-chromium', use: { ...devices['Pixel 7'] } },
    { name: 'mobile-webkit', use: { ...devices['iPhone 13'], defaultBrowserType: 'webkit' } },
  ],
  webServer: {
    command: `pnpm exec vite preview --base /watermark/ --host 127.0.0.1 --port ${port} --strictPort`,
    url: `${baseURL}/watermark/`,
  },
})
