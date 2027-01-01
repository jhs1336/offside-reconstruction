/** Whether the developer tools are part of this build: their key was set when it was made (vite.config.ts). */
declare const __DEV_TOOLS__: boolean;
/** What the app is called: `name` in app-name.json, at the top of the repository. */
declare const __APP_NAME__: string;
/** This build is the website's (`pnpm build --mode website`): it starts a backend only when one is needed (`site/`). */
declare const __WEBSITE__: boolean;
/** This build is the desktop app's (`pnpm build --mode desktop`). */
declare const __DESKTOP__: boolean;
/** Which backend the website's build belongs to: changes with its code (vite.config.ts). Empty for the others. */
declare const __ANSWERS__: string;
