/** What the answer rests on that nobody has settled, each with the shortest way to settle it. */
import type { Doubt } from '../../offside/offside-api';
import { setAttackTeam, setBall, setOpponentsOutOfView, setPersonTeam } from '../../selection/selection-api';
import type { TeamId } from '../../teams/teams-api';
import { Alert, Button } from '../ui/controls';
import { stepIndex } from './steps';
import type { Work, WorkProps } from './work';

/** Put someone in a team (null: in neither), however they came to be here. */
export function putInTeam(work: Work, key: string, team: TeamId | null): Promise<unknown> {
  const { id, people, byKey } = work;
  return byKey.get(key)?.origin === 'manual' ? people.change(() => setPersonTeam(id, key, team)) : people.setTeam(key, team);
}

/** One of them in words, and what can be done about it right here. */
export function Settle({ work, doubt }: WorkProps & { readonly doubt: Doubt }) {
  const { id, people, step } = work;
  const { code, key } = doubt;
  const act = (text: string, does: () => unknown) => <Button key={text} disabled={people.busy} onClick={() => void does()}>{text}</Button>;
  const goTo = (to: 'pitch' | 'players' | 'teams', name: string) => (step.id === to ? null : act(`Go to ${name}`, () => work.goTo(stepIndex(to))));
  const teams = [0, 1] as const;
  const point = (text: string) => act(text, () => {
    if (work.shown === '3d') work.setLayout({ show: 'both' });
    work.setTool({ id: 'ball' });
  });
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
      case 'no_ball':
        return point('Place the ball');
      case 'faint_ball':
        return [ball !== null ? act('It is right', () => people.change(() => setBall(id, { image: ball.image }))) : null, point('Move the ball')];
      case 'no_second_last':
        return goTo('players', 'Players');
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

/** Beside the answer for one attacker: why there is no verdict, else what to look at all the same. */
export function Doubts({ work, of }: WorkProps & { readonly of: readonly Doubt[] }) {
  const open = of.length > 0 ? of : (work.result?.doubts ?? []).filter((d) => d.withholds === 'none');
  if (open.length === 0) return null;
  return (
    <section className="section">
      <Alert title={of.length === 0 ? 'Worth a look' : of.length === 1 ? 'Settle this for a verdict' : 'Settle these for a verdict'}>
        <ul className="doubts">{open.map((d) => <li key={`${d.code} ${d.key ?? ''}`}><Settle work={work} doubt={d} /></li>)}</ul>
      </Alert>
    </section>
  );
}
