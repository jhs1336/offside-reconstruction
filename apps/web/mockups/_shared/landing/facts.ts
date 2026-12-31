/**
 * What the landing pages say about the app, in one place so that all
 * of them say the same. From README.md and docs/release-plan.md; the website's limits
 * are the plan's, which are assumed until they are decided.
 */

/** From `app-name.json`, at the top of the repository. */
export const APP = __APP_NAME__;

export const WEBSITE = {
  clip: '30 seconds',
  size: '200 MB',
  perDay: '2 clips a day',
} as const;
export const LICENCE = 'AGPL-3.0';

/** What differs between the two ways to use it: what, on the website, in the Windows app. */
export const COMPARE: readonly (readonly [string, string, string])[] = [
  ['Price', 'Free', 'Free'],
  ['To start', 'Open it in your browser', 'Install it on Windows'],
  ['Video length', `Clips of up to ${WEBSITE.clip}, ${WEBSITE.size}`, 'Any length, whole matches too'],
  ['How many', WEBSITE.perDay, 'No limit'],
  ['Your videos', 'Uploaded, and deleted when you leave', 'Stay on your computer'],
  ['Your calls', 'Saved in your browser', 'Saved as projects on your computer'],
  ['Graphics card', 'Not needed', 'NVIDIA or Intel is fastest'],
];

export const QUESTIONS: readonly (readonly [string, string])[] = [
  ['What does it cost?', 'Nothing. There is no paid version and no account to make. The source code is public.'],
  ['Which videos work?', 'Broadcast footage works best, with some of the pitch’s lines in view. For a high, wide camera such as a club’s own, you will probably place the pitch lines by hand, which the app helps with.'],
  ['How exact is it?', 'On the calls saved so far, the ± is mostly between 30 and 80 cm. It is good for clear calls and honest about tight ones.'],
  ['Do I need a powerful computer?', 'Not for the website. The download is fastest with an NVIDIA or Intel graphics card. It also runs without one, more slowly.'],
];

/** The four steps, in the example and on a video of one's own: what to do, what the app does for it, what is left. */
export const HOW: readonly (readonly [string, string, string])[] = [
  ['Find the pass', 'Finds the touches of the ball and offers the frames.', 'Open a video and stop at the pass, or take one it found.'],
  ['Check the pitch', 'Finds the painted lines and works out where the camera stood.', 'Confirm that the lines fit.'],
  ['Pick a player', 'Finds everyone and the ball, sorts the teams, and rebuilds each player in 3D.', 'Choose the attacker you want to check.'],
  ['View in 3D', 'Draws the line and measures every attacker to it.', 'Look round from any side, and make your decision.'],
];
