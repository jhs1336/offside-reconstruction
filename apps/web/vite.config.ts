import { createHash } from 'node:crypto';
import { cpSync, existsSync, readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadEnv, type Plugin } from 'vite';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

const REPO = fileURLToPath(new URL('../..', import.meta.url));
const { name } = JSON.parse(readFileSync(`${REPO}/app-name.json`, 'utf8')) as { name: string };
/** The website's files, for the Worker (deploy/website/worker), and the demos that go with them. */
const SITE = `${REPO}/deploy/website/dist`;
const DEMOS = `${REPO}/deploy/website/demos`;
/** The desktop app's, which its launcher serves (deploy/desktop). */
const DESKTOP = `${REPO}/deploy/desktop/dist`;

/**
 * Changes with the backend's code. What a backend answered is saved in the visitor's browser (src/site/look.ts), and
 * is not shown any more once another one may answer something else.
 */
function answersOf(): string {
  const hash = createHash('sha256');
  const files = readdirSync(`${REPO}/backend`, { recursive: true, encoding: 'utf8' }).filter((f) => f.endsWith('.py')).map((f) => f.replaceAll('\\', '/')).sort();
  for (const file of files) hash.update(`${file}\0${readFileSync(`${REPO}/backend/${file}`, 'utf8').replaceAll('\r', '')}\0`);
  return hash.digest('hex').slice(0, 16);
}

const named = (): Plugin => ({ name: 'app-name', transformIndexHtml: (html) => html.replaceAll('%APP_NAME%', name) });
/** What only the website has beside the app: its demos, and headers for its pages (Cloudflare reads `_headers`). */
const website = (): Plugin => ({
  name: 'website',
  generateBundle() {
    this.emitFile({
      type: 'asset',
      fileName: '_headers',
      source: ['/*', '  X-Content-Type-Options: nosniff', '  X-Frame-Options: DENY', '  Referrer-Policy: same-origin', '/assets/*', '  Cache-Control: public, max-age=31536000, immutable', ''].join('\n'),
    });
  },
  closeBundle() {
    if (existsSync(DEMOS)) cpSync(DEMOS, `${SITE}/demos`, { recursive: true });
    else this.warn('There are no demos: see deploy/website/demos.py.');
  },
});

export default defineConfig(({ mode }) => {
  const [site, desktop] = [mode === 'website', mode === 'desktop'];
  // The developer tools are built in only where their key is set, in the
  // environment or the repository's .env, as for the backend
  // (backend/api/dev_access.py). The key itself goes nowhere from here. The
  // tests cover them whether or not there is one, and what is released never has them.
  const devTools = !site && !desktop && (process.env.VITEST !== undefined || Boolean(loadEnv(mode, REPO, 'OFFSIDE_DEV_TOOLS_KEY').OFFSIDE_DEV_TOOLS_KEY?.trim()));
  return {
    plugins: [react(), named(), ...(site ? [website()] : [])],
    define: { __DEV_TOOLS__: JSON.stringify(devTools), __APP_NAME__: JSON.stringify(name), __WEBSITE__: JSON.stringify(site), __DESKTOP__: JSON.stringify(desktop), __ANSWERS__: JSON.stringify(site ? answersOf() : '') },
    // Two pages: the app, and the workbench with every tool and measurement. What is released has the app alone.
    build: {
      ...(site || desktop ? { outDir: site ? SITE : DESKTOP, emptyOutDir: true } : {}),
      rolldownOptions: { input: site || desktop ? ['index.html'] : ['index.html', 'workbench.html'] },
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
