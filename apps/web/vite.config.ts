import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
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
});
