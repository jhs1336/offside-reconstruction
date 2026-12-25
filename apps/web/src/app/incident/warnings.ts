/**
 * The backend's warnings that a user can follow and do something about, in the
 * app's words. It has many more, on how sure each calculation is: those are for
 * the developer tools. One that is not listed here is not shown, so a new one
 * stays out until somebody has written it for the user.
 */
import type { Pipeline, StageId } from './plan';

type Say = string | ((found: RegExpMatchArray) => string);
const again = (what: string, where: string): Say => ([, n]) =>
  `${n === '1' ? `A ${what} you set was` : `${n} ${what}s you set were`} lost when this was made again. Set ${n === '1' ? 'it' : 'them'} again in ${where}.`;

const RULES: Partial<Record<StageId, readonly (readonly [RegExp, Say])[]>> = {
  pitch: [
    [/^The fit is mirrored/, 'The pitch comes out mirrored. Two of the lines or corners you placed are probably swapped.'],
    [/fit any homography exactly/, 'What you placed is only just enough, so a mistake in it would not show. Add one more line or corner.'],
    [/^The fit is loose/, 'A small slip in what you placed would move the pitch a lot. Add a line that runs another way, or a corner far from the others.'],
    [/cover \d+% of the frame/, 'What you placed is all close together. Add something in another part of the picture.'],
    [/^The fitted pitch misses your (point|line) for the (.+) by \d+ px/, ([, what, name]) => `Your ${what === 'line' ? 'line' : 'corner'} for the ${name} does not agree with the rest. Check it.`],
    [/^The camera is behind a goal line/, 'From behind a goal both ends look alike. If the goals are the wrong way round, press Swap ends.'],
    [/^The network did not recognise enough markings/, 'Few lines were recognised. Check that each blue line is on the right painted one.'],
  ],
  people: [
    [/^(\d+) earlier role correction/, again('role', 'Players')],
    [/does not tell players, goalkeepers and referees apart/, 'Goalkeepers and referees were not told apart. Set them in Players.'],
  ],
  teams: [
    [/^Too few players with a visible kit/, 'The teams could not be told apart. Set them in Teams.'],
    [/^The two kits found are much alike/, 'The two kits look much alike. Check who is in which team.'],
    // Not that a goalkeeper has no team: one near the goal counts as defending it all the same.
    [/^(\d+) earlier team correction/, again('team', 'Teams')],
  ],
  feet: [[/stands above the calibration's horizon/, 'Someone could not be put on the pitch and is left out. If they matter, add them in Players.']],
};

/** What to tell the user of a part's warnings: often nothing. */
export function forUser(part: StageId, warnings: readonly string[]): readonly string[] {
  const said = warnings.flatMap((text) => {
    for (const [pattern, say] of RULES[part] ?? []) {
      const found = text.match(pattern);
      if (found) return [typeof say === 'string' ? say : say(found)];
    }
    return [];
  });
  return [...new Set(said)];
}

const ABOUT: readonly (readonly [StageId, string])[] = [['pitch', 'Pitch'], ['people', 'Players'], ['teams', 'Teams'], ['feet', 'Players']];
/** Everything worth telling about what has been made so far. */
export const warningsIn = (plan: Pipeline | null) =>
  ABOUT.flatMap(([part, about]) => forUser(part, plan?.stages.find((s) => s.id === part)?.warnings ?? []).map((text) => ({ about, text })));
