/** What the answer rests on that nobody has settled, each with the shortest way to settle it. */
import type { AttackerMargin, Doubt } from '../../offside/offside-api';
import { addMissing, confirmFound, nobodyThere, setAttackTeam, setBall, setOpponentsOutOfView, setPersonTeam } from '../../selection/selection-api';
import type { TeamId } from '../../teams/teams-api';
import { Alert, Button } from '../ui/controls';
import { stepIndex } from './steps';
import type { PersonRole } from '../../detection/detection-api';
import type { MissingPerson } from '../../selection/selection-api';
import type { Work, WorkProps } from './work';

/** Put someone in a team (null: in neither), however they came to be here. */
export function putInTeam(work: Work, key: string, team: TeamId | null): Promise<unknown> {
  const { id, people, byKey } = work;
  return byKey.get(key)?.origin === 'manual' ? people.change(() => setPersonTeam(id, key, team)) : people.setTeam(key, team);
}

/** The ball the user confirmed is the one that was found, set where it was. */
export function ballConfirmed({ selection }: Work): boolean {
  const [ball, found] = [selection?.ball ?? null, selection?.automatic_ball ?? null];
  return ball !== null && found !== null && ball.source === 'corrected' && ball.image[0] === found.image[0] && ball.image[1] === found.image[1] && ball.height_m === found.height_m;
}
/** So is the number of defenders out of the picture. */
export function unseenConfirmed({ inputs }: Work): boolean {
  const hidden = inputs?.hidden ?? null;
  return hidden !== null && hidden.source === 'corrected' && hidden.count === hidden.automatic_count;
}

/** Someone the frames around show: added with their outline if this frame has one, else where they stood. */
function addThem(work: Work, m: MissingPerson, team: TeamId | null = null): Promise<unknown> {
  return m.detection_id !== null ? work.changeRole(m.detection_id, m.class_name as PersonRole) : work.people.change(() => addMissing(work.id, m.id, team));
}
/** The ways to add them: with a team to choose where it is not known. Whoever has an outline gets one by their kit. */
export function waysToAdd(work: Work, m: MissingPerson): readonly { readonly text: string; readonly does: () => Promise<unknown> }[] {
  if (m.team !== null || m.detection_id !== null) return [{ text: 'Add them', does: () => addThem(work, m) }];
  return ([0, 1] as const).map((t) => ({ text: `Add to ${work.teamName(t)}`, does: () => addThem(work, m, t) }));
}
export const nobodyIsThere = (work: Work, m: MissingPerson) => work.people.change(() => nobodyThere(work.id, m.id));
/** The dashed box they are in, close up on the footage. */
export function lookCloser(work: Work, { box: b }: MissingPerson) {
  if (work.shown === '3d') work.setLayout({ show: 'both' });
  work.picture.current?.zoomTo({ x: b.x_min, y: b.y_min, w: b.x_max - b.x_min, h: b.y_max - b.y_min });
}

/** The next click on the footage places the ball. */
export function moveBall(work: Work) {
  if (work.shown === '3d') work.setLayout({ show: 'both' });
  work.setTool({ id: 'ball' });
}

/** One of them in words, and what can be done about it right here. */
export function Settle({ work, doubt }: WorkProps & { readonly doubt: Doubt }) {
  const { id, people, step } = work;
  const { code, key } = doubt;
  const act = (text: string, does: () => unknown) => <Button key={text} disabled={people.busy} onClick={() => void does()}>{text}</Button>;
  const goTo = (to: 'moment' | 'pitch' | 'players' | 'teams' | 'bodies', name: string) => (step.id === to ? null : act(`Go to ${name}`, () => work.goTo(stepIndex(to))));
  const teams = [0, 1] as const;
  const point = (text: string) => act(text, () => moveBall(work));
  const ball = work.selection?.ball ?? null;
  const actions = () => {
    switch (code) {
      case 'attack_guessed':
      case 'attack_contested':
      case 'attack_passer':
        return teams.map((t) => act(`${work.teamName(t)} attacks`, () => people.change(() => setAttackTeam(id, t))));
      case 'attack_contradicted':
        return goTo('teams', 'Teams');
      case 'team':
        return key === null ? null : [...teams.map((t) => act(work.teamName(t), () => putInTeam(work, key, t))), act('Neither', () => putInTeam(work, key, null))];
      case 'unseen':
        return [act('Nobody is there', () => people.change(() => setOpponentsOutOfView(id, 0))), act('One is there', () => people.change(() => setOpponentsOutOfView(id, 1)))];
      case 'unseen_more': // the goalkeeper is one of them
        return [act('Count only the goalkeeper', () => people.change(() => setOpponentsOutOfView(id, 1))), act('Count another defender', () => people.change(() => setOpponentsOutOfView(id, 2)))];
      case 'missing_person': {
        const m = people.status?.missing?.find((x) => x.id === key);
        return m === undefined ? null : [...waysToAdd(work, m).map((w) => act(w.text, w.does)), act('Nobody is there', () => nobodyIsThere(work, m)), act('Look closer', () => lookCloser(work, m))];
      }
      case 'no_ball':
        return point('Place the ball');
      case 'faint_ball':
        return [ball !== null ? act('It is right', () => people.change(() => setBall(id, { image: ball.image }))) : null, point('Move the ball')];
      case 'preview':
        return goTo('bodies', 'Bodies');
      case 'no_second_last':
        return goTo('players', 'Players');
      case 'too_coarse':
        switch (doubt.source) {
          case 'ball_localization': return point('Move the ball');
          case 'player_localization': return goTo('players', 'Players');
          case 'pose_estimation': return goTo('bodies', 'Bodies');
          case 'contact_time': return goTo('moment', 'Moment');
          default: return goTo('pitch', 'Pitch');
        }
      case 'pitch_low':
      case 'pitch_apart':
        return [act('Confirm pitch', () => people.change(() => confirmFound(id, 'pitch'))), goTo('pitch', 'Pitch')];
      default:
        return goTo('pitch', 'Pitch');
    }
  };
  return (
    <>
      <p>{work.say(doubt.text)}</p>
      <div className="actions">{actions()}</div>
    </>
  );
}

/** What to say about one attacker's answer: why it has no verdict, else what to look at all the same. */
export function openFor(work: Work, a: AttackerMargin): readonly Doubt[] {
  const of = a.doubts ?? [];
  // Another defender out of view only moves the line nearer the goal: whoever is behind it stays behind it.
  // A ball that is hard to see, but does not decide it, is only asked about (`Asks`).
  const stands = (d: Doubt) => d.withholds === 'none' && d.code !== 'faint_ball' && !(d.code === 'unseen_more' && a.classification === 'onside_position');
  return of.length > 0 ? of : (work.result?.doubts ?? []).filter(stands);
}

/** Beside the answer for one attacker. */
export function Doubts({ work, a }: WorkProps & { readonly a: AttackerMargin }) {
  const of = a.doubts ?? [];
  const open = openFor(work, a);
  if (open.length === 0) return null;
  const look = open.some((d) => d.code === 'unseen_more') ? 'Check before relying on this' : 'Worth a look';
  return (
    <section className="section">
      <Alert title={of.length === 0 ? look : of.length === 1 ? 'Settle this for a verdict' : 'Settle these for a verdict'}>
        <ul className="doubts">{open.map((d) => <li key={`${d.code} ${d.key ?? ''}`}><Settle work={work} doubt={d} /></li>)}</ul>
      </Alert>
    </section>
  );
}
