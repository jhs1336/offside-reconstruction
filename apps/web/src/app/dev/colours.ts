/** Colours that mean something in what the developer tools draw, the same everywhere. */
export const GOOD = '#8fd0a6';
export const WARN = '#ffcf70';
export const BAD = '#ff9a8d';
export const QUIET = '#a1a5ac';
export const LEFT = '#ff9a2e';
export const RIGHT = '#3aa0ff';
/** The two kits, told apart on grass whatever their own colours are. */
export const KIT = ['#ffb000', '#00c2ff'] as const;
export const kitColour = (team: number | null | undefined) => (team === 0 || team === 1 ? KIT[team] : QUIET);
export const LEVEL: Readonly<Record<string, string>> = { high: GOOD, medium: WARN, low: BAD };
/** An error in the frame, for a frame `width` wide: fine, noticeable, wrong. */
export const errorColour = (px: number, width: number) => (px <= (3 * width) / 1280 ? GOOD : px <= (8 * width) / 1280 ? WARN : BAD);
export const sideColour = (name: string) => (name.startsWith('left_') ? LEFT : name.startsWith('right_') ? RIGHT : '#ffffff');
