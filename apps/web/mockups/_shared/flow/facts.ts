/** More of the same incident, for the steps before the offside one. Copied from its saved files. */
import { frameTime, people, scene } from '../data';

const THUMBS = import.meta.glob<string>('../media/touch-*.jpg', { eager: true, query: '?url', import: 'default' });
/** What Find passes gave for 0:26 to 0:33 of this video: frame, how sure, what. The pass at 757 was not among them. */
export const touches = ([[707, 36, 'Touch, left foot'], [713, 49, 'Touch, right foot'], [769, 67, 'Pass, left foot'], [820, 59, 'Pass, right foot']] as const)
  .map(([n, sure, what]) => ({ n, sure, what, time: frameTime(n), thumb: THUMBS[`../media/touch-${n}.jpg`] }));
export const VIDEO_FRAMES = 1670;

/** calibration.json: its own rating, and how far the drawn lines are from the painted ones. */
export const calibration = {
  rating: 'Medium confidence',
  why: 'Some markings do not line up with the fit. Look at the drawn lines before you go on.',
  linePx: 0.9,
  landmarkPx: 8.9,
  markings: 9,
};

const REGION: Readonly<Record<string, string>> = { head: 'Head', torso: 'Torso' };
const title = (id: string) => REGION[id] ?? id.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase());
interface Check {
  readonly px: number;
  readonly silhouette: number;
  readonly regions: readonly { readonly name: string; readonly px: number }[];
}
/** How well each body, drawn back through the camera, sits on the video. */
export const checks: ReadonlyMap<string, Check> = new Map(
  scene.reprojection!.people.map((p) => [
    p.key,
    {
      px: p.median_px ?? 0,
      silhouette: Math.round((p.silhouette_iou ?? 0) * 100),
      regions: p.groups.filter((g) => g.median_px !== null).map((g) => ({ name: title(g.group), px: g.median_px! })),
    },
  ]),
);
export const found: ReadonlyMap<string, { readonly score: number; readonly within: number; readonly at: readonly number[] }> = new Map(
  scene.selection.people.map((p) => [p.key, { score: Math.round((p.score ?? 0) * 100), within: Math.round((p.uncertainty_m ?? 0) * 196), at: p.pitch_m ?? [0, 0] }]),
);
const outfield = people.filter((p) => p.kit !== 'keeper').map((p) => p.key).sort();
/** Before the teams are known nobody is an attacker or a defender yet. */
export const plainName = (key: string) => (outfield.includes(key) ? `Player ${outfield.indexOf(key) + 1}` : 'Goalkeeper');
const PART: Readonly<Record<string, string>> = { det_004: 'Passer', det_010: 'Attacker', det_002: 'Attacker', det_001: 'Attacker', det_009: 'Last opponent', det_006: 'Second-last opponent' };
export const partOf = (key: string) => PART[key] ?? (people.find((p) => p.key === key)?.kit === 'gold' ? 'Attacker' : 'Defender');
