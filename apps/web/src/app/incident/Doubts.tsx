/** What the answer rests on that nobody has settled, each with the shortest way to settle it. */
import type { AttackerMargin, Doubt } from '../../offside/offside-api';
import { confirmFound, setAttackTeam, setBall, setOpponentsOutOfView, setPersonTeam } from '../../selection/selection-api';
import type { TeamId } from '../../teams/teams-api';
import { Alert, Button } from '../ui/controls';
import type { Check } from './quality';
import { stepIndex } from './steps';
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
      case 'no_ball':
        return point('Place the ball');
      case 'faint_ball':
        return [ball !== null ? act('It is right', () => people.change(() => setBall(id, { image: ball.image }))) : null, point('Move the ball')];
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
function openFor(work: Work, a: AttackerMargin): readonly Doubt[] {
  const of = a.doubts ?? [];
  // Another defender out of view only moves the line nearer the goal: whoever is behind it stays behind it.
  const stands = (d: Doubt) => d.withholds === 'none' && !(d.code === 'unseen_more' && a.classification === 'onside_position');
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

/** At most this many are asked at once: the ones that matter most. */
const ASKED = 3;
/** Asked by a doubt already, with its own buttons. */
const ASKS: Readonly<Record<string, Check['what']>> = { pitch_low: 'pitch', unseen_more: 'unseen', faint_ball: 'ball' };

/** What the user can see for themselves, each confirmed with a press or put right. */
export function Confirmables({ work, checks }: WorkProps & { readonly checks: readonly Check[] }) {
  const { id, people } = work;
  const ball = work.selection?.ball ?? null;
  const hidden = work.inputs?.hidden?.count ?? 0;
  const confirm = ({ what, key }: Check) => people.change(() => (
    what === 'ball' ? setBall(id, { image: ball!.image }) : what === 'unseen' ? setOpponentsOutOfView(id, hidden) : confirmFound(id, what, key)));
  const other = ({ what, key }: Check): readonly [string, () => unknown] | null => {
    switch (what) {
      case 'pitch': return ['Go to Pitch', () => work.goTo(stepIndex('pitch'))];
      case 'everyone': return ['Go to Players', () => work.goTo(stepIndex('players'))];
      case 'ball': return ['Move the ball', () => moveBall(work)];
      case 'unseen': return hidden < 2 ? ['Count another defender', () => people.change(() => setOpponentsOutOfView(id, hidden + 1))] : null;
      case 'person': return [work.step.id === 'teams' ? 'Show them' : 'Go to Teams', () => {
        work.pick(key!);
        if (work.step.id !== 'teams') work.goTo(stepIndex('teams'));
      }];
    }
  };
  const tip = (c: Check) => (c.score != null ? `Raises the score to ${c.score}` : c.narrows ? 'Makes the ± smaller' : 'Settles this question');
  return (
    <ul className="doubts">
      {checks.map((c) => {
        const instead = other(c);
        return (
          <li key={`${c.what} ${c.key ?? ''}`}>
            <p>{work.say(c.text)}</p>
            <div className="actions">
              <Button disabled={people.busy} tip={tip(c)} onClick={() => void confirm(c)}>Confirm</Button>
              {instead !== null ? <Button kind="quiet" disabled={people.busy} onClick={() => void instead[1]()}>{instead[0]}</Button> : null}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

/** What could change this answer and the user can see. */
export function Checks({ work, a }: WorkProps & { readonly a: AttackerMargin }) {
  const { quality } = work;
  if (quality === null || quality.about !== a.key) return null;
  const asked = new Set(openFor(work, a).map((d) => ASKS[d.code]));
  const checks = (quality.checks ?? []).filter((c) => !asked.has(c.what)).slice(0, ASKED);
  if (checks.length === 0) return null;
  return <section className="section"><Alert title="Is this right?"><Confirmables work={work} checks={checks} /></Alert></section>;
}
