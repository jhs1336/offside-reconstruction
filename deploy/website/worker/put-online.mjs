// Puts the website online, unless something in it must not be shown.
//
//     pnpm put-online
//
// The demos show match footage, and most of it belongs to somebody. demos.py
// writes down whether it may be shown, which only a person can know.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const here = (path) => fileURLToPath(new URL(path, import.meta.url));
const stop = (why) => {
  console.error(why);
  process.exit(1);
};
if (!existsSync(here('../dist/index.html'))) stop('The interface is not built yet. In apps/web, run: pnpm build --mode website');
const demos = existsSync(here('../dist/demos/index.json')) ? JSON.parse(readFileSync(here('../dist/demos/index.json'), 'utf8')) : [];
const unsure = demos.filter((d) => d.may_be_shown !== true);
if (unsure.length > 0) {
  stop(`Not put online: nobody has said that the footage of these demos may be shown.\n${unsure.map((d) => `  ${d.name ?? d.file_name} (${d.id})`).join('\n')}\nIf it may, make them again with demos.py --may-be-shown. If not, delete deploy/website/demos. Then build again.`);
}
if (process.argv.includes('--check')) console.log(`${demos.length} demos, all of which may be shown.`);
else process.exit(spawnSync(process.execPath, [here('node_modules/wrangler/bin/wrangler.js'), 'deploy'], { stdio: 'inherit', cwd: here('.') }).status ?? 1);
