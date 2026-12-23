import { fileURLToPath } from 'node:url';
import { loadEnv } from 'vite';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

const REPO = fileURLToPath(new URL('../..', import.meta.url));

export default defineConfig(({ mode }) => {
  // The developer tools are built in only where their key is set, in the
  // environment or the repository's .env, as for the backend
  // (backend/api/dev_access.py). The key itself goes nowhere from here. The
  // tests cover them whether or not there is one.
  const devTools = process.env.VITEST !== undefined || Boolean(loadEnv(mode, REPO, 'OFFSIDE_DEV_TOOLS_KEY').OFFSIDE_DEV_TOOLS_KEY?.trim());
  return {
    plugins: [react()],
    define: { __DEV_TOOLS__: JSON.stringify(devTools) },
    // Two pages: the app, and the workbench with every tool and measurement.
    build: {
      rolldownOptions: { input: ['index.html', 'workbench.html'] },
    },
    server: {
      // Same-origin calls to the local FastAPI backend, so it needs no CORS.
      proxy: {
        '/api': 'http://127.0.0.1:8000',
      },
    },
    test: {
      environment: 'jsdom',
      globals: true,
      setupFiles: './src/test/setup.ts',
    },
  };
});
