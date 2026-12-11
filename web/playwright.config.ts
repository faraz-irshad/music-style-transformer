import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  reporter: 'line',
  outputDir: '/tmp/music-style-transformer-playwright-results',
  use: {
    baseURL: 'http://127.0.0.1:8173',
    trace: 'off',
    screenshot: 'off',
    video: 'off',
  },
  webServer: {
    command: `${process.env.PYTHON ?? '../.venv-inference/bin/python'} ../tests/e2e/server.py`,
    url: 'http://127.0.0.1:8173/api/health',
    env: { PYTHONPATH: '../src', ACCOMPANIMENT_MODE: 'demo', E2E_PORT: '8173' },
    reuseExistingServer: false,
    timeout: 30_000,
  },
});