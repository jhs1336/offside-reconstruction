/** What the open step asks the user to confirm: a button over the pictures, and the panel that drops from it. */
import {
  confirmFound, resetBall, resetOpponentsOutOfView, setAttackTeam, setBall, setOpponentsOutOfView, takeBack,
} from '../../selection/selection-api';
import { Button } from '../ui/controls';
import { Icon } from '../ui/Icon';
import { ballConfirmed, lookCloser, moveBall, nobodyIsThere, openFor, unseenConfirmed, waysToAdd } from './Doubts';
import type { Check } from './quality';
import { stepIndex } from './steps';
import type { Work, WorkProps } from './work';

interface Act {
  readonly text: string;
  readonly does: () => unknown;
  /** The other way out, beside the one that confirms. */
  readonly quiet?: boolean;
  readonly tip?: string;
}
interface Ask {
  readonly id: string;
  readonly text: string;
  readonly acts: readonly Act[];
}
interface Said {
  readonly name: string;
  readonly undo: () => ReturnType<typeof takeBack>;
}
interface Asked {
  readonly open: readonly Ask[];
  readonly said: readonly Said[];
}

/** At most this many of a kind at once: the ones that matter most. */
const MOST = 3;
const same = (a: Check, b: Check) => a.what === b.what && a.key === b.key;
const once = (checks: readonly Check[]) => checks.filter((c, i) => checks.findIndex((x) => same(x, c)) === i);

/** Something the user can see for themselves: right with a press, or the way to put it right. */
function toAsk(work: Work, c: Check): Ask {
  const { id, people, step } = work;
  const { what, key } = c;
  const hidden = work.inputs?.hidden?.count ?? 0;
  const yes = () => people.change(() => (
    what === 'ball' ? setBall(id, { image: work.selection!.ball!.image }) : what === 'unseen' ? setOpponentsOutOfView(id, hidden) : confirmFound(id, what, key)));
  const other = (): readonly [string, () => unknown] | null => {
    switch (what) {
      case 'pitch': return ['Go to Pitch', () => work.goTo(stepIndex('pitch'))];
      case 'everyone': return step.id === 'players' ? ['Add someone', () => work.setTool({ id: 'add' })] : ['Go to Players', () => work.goTo(stepIndex('players'))];
      case 'ball': return ['Move the ball', () => moveBall(work)];
      case 'unseen': return hidden < 2 ? ['Count another defender', () => people.change(() => setOpponentsOutOfView(id, hidden + 1))] : null;
      case 'person': return [step.id === 'teams' ? 'Show them' : 'Go to Teams', () => {
        work.pick(key!);
        if (step.id !== 'teams') work.goTo(stepIndex('teams'));
      }];
    }
  };
  const instead = other();
  const tip = step.id === 'players' ? undefined : c.score != null ? `Raises the score to ${c.score}` : c.narrows ? 'Makes the ± smaller' : 'Settles this question';
  return {
    id: `${what} ${key ?? ''}`,
    text: work.say(c.text),
    acts: [{ text: 'Confirm', does: yes, tip }, ...(instead === null ? [] : [{ text: instead[0], does: instead[1], quiet: true }])],
  };
}

const check = (what: Check['what'], text: string, key: string | null = null): Check => ({ what, key, text, narrows: false });

function inPlayers(work: Work): readonly Check[] {
  const { selection, people } = work;
  if (selection === null || selection.people.length === 0) return [];
  return [
    ...(people.status?.confirmed?.everyone === 'said' ? [] : [check('everyone', 'Every player you can see has a label with their number, or GK.')]),
    ...(selection.ball?.source === 'automatic' ? [check('ball', 'The ball’s ring is on the ball.')] : []),
  ];
}
/** Whoever the frames around show and this one does not, in the dashed boxes. */
const absent = (work: Work): readonly Ask[] => (work.people.status?.missing ?? []).slice(0, MOST).map((m) => ({
  id: m.id,
  text: m.kind === 'hidden' ? 'A player with no label seems to be hidden in the dashed box.' : 'There seems to be a player with no label in the dashed box.',
  acts: [
    ...waysToAdd(work, m),
    { text: 'Nobody is there', does: () => nobodyIsThere(work, m), quiet: true },
    { text: 'Look closer', does: () => lookCloser(work, m), quiet: true },
  ],
}));
/** Whoever an answer hangs on, as the backend asks or as a verdict waits for. */
function inTeams(work: Work): readonly Check[] {
  const { quality, byKey } = work;
  const waited = (work.result?.attackers ?? []).flatMap((a) => a.doubts ?? []).flatMap((d) => {
    const p = d.code === 'team' && d.key !== null ? byKey.get(d.key) : undefined;
    return p === undefined ? [] : [check('person', p.team === null ? `${p.key} is in neither team.` : `${p.key} is a player in Team ${p.team === 0 ? 'A' : 'B'}.`, p.key)];
  });
  return once([...(quality?.raises ?? []), ...(quality?.checks ?? []), ...waited])
    .filter((c) => c.what === 'person' && byKey.get(c.key!)?.team_source === 'automatic' && byKey.get(c.key!)?.confirmed !== 'said')
    // Whoever is picked is asked about too.
    .filter((c, i) => i < MOST || c.key === work.current);
}
/** Asked by a doubt beside the answer already, with its own buttons. */
const ASKS: Readonly<Record<string, Check['what']>> = { pitch_low: 'pitch', pitch_apart: 'pitch', unseen_more: 'unseen', faint_ball: 'ball' };
/** What could change the answer looked at, then what raises the score. */
function inOffside(work: Work): readonly Check[] {
  const { quality, attacker: a, result } = work;
  const beside = new Set(a === null ? [] : openFor(work, a).map((d) => ASKS[d.code]));
  const left = (checks: readonly Check[] | undefined) => (checks ?? []).filter((c) => !beside.has(c.what)).slice(0, MOST);
  const faint = result?.doubts?.some((d) => d.code === 'faint_ball' && d.withholds === 'none') && !beside.has('ball');
  return once([
    ...(faint ? [check('ball', 'The ball’s ring is on the ball, which is barely visible in this frame.')] : []),
    ...(a !== null && quality?.about === a.key ? left(quality.checks) : []),
    ...left(quality?.raises),
  ]);
}

/** Who attacks is a guess, or a close call: pressing the right team settles it. */
function whoAttacks(work: Work): readonly Ask[] {
  if (work.selection?.attack.team_source !== 'automatic') return [];
  return (work.result?.doubts ?? []).filter(isGuess).map((d) => ({
    id: d.code,
    text: work.say(d.text),
    acts: ([0, 1] as const).map((t) => ({ text: `${work.teamName(t)} attacks`, does: () => work.people.change(() => setAttackTeam(work.id, t)) })),
  }));
}
const isGuess = ({ code }: { readonly code: string }) => ['attack_guessed', 'attack_contested', 'attack_passer'].includes(code);

/** What was confirmed that this step is about, and how to take it back. */
function saidIn(work: Work): readonly Said[] {
  const { id, people, step } = work;
  const confirmed = people.status?.confirmed;
  const at = (...steps: readonly string[]) => step.id === 'offside' || steps.includes(step.id);
  return [
    ...(at() && confirmed?.pitch === 'said' ? [{ name: 'The pitch', undo: () => takeBack(id, 'pitch') }] : []),
    ...(at('players') && confirmed?.everyone === 'said' ? [{ name: 'Everyone has a label', undo: () => takeBack(id, 'everyone') }] : []),
    ...(at('players') && ballConfirmed(work) ? [{ name: 'The ball', undo: () => resetBall(id) }] : []),
    ...(at() && unseenConfirmed(work) ? [{ name: 'Defenders out of the picture', undo: () => resetOpponentsOutOfView(id) }] : []),
    ...(at('teams') ? (work.selection?.people ?? []) : []).filter((p) => p.confirmed === 'said')
      .map((p) => ({ name: `${work.nameOf(p.key)}${p.team === null ? '' : `, ${work.teamName(p.team)}`}`, undo: () => takeBack(id, 'person', p.key) })),
  ];
}

/** `goToFrame`: show another frame, on the first step. */
export function asksOf(work: Work, goToFrame?: (frame: number) => void): Asked {
  if (!work.loaded) return { open: [], said: [] };
  const asks = (checks: readonly Check[]) => checks.map((c) => toAsk(work, c));
  switch (work.step.id) {
    case 'moment': {
      const near = work.suggestedMoment;
      if (near === null || goToFrame === undefined) return { open: [], said: [] };
      return {
        said: [],
        open: [{
          id: 'moment',
          text: work.say(work.plan?.stages[0].reason ?? 'The ball may be touched at another frame.'),
          acts: [{ text: 'Go to it', does: () => goToFrame(near.frame_index) }, { text: 'Mine is right', does: work.keepMoment, quiet: true }],
        }],
      };
    }
    case 'players': return { open: [...absent(work), ...asks(inPlayers(work))], said: saidIn(work) };
    case 'teams': return { open: [...whoAttacks(work), ...asks(inTeams(work))], said: saidIn(work) };
    case 'offside': return { open: asks(inOffside(work)), said: saidIn(work) };
    // The pitch is confirmed beside what is said about its fit.
    default: return { open: [], said: [] };
  }
}

/** It stays open while the pictures are looked at, and makes way for a tool in the hand. */
export function Asks({ work, goToFrame }: WorkProps & { readonly goToFrame?: (frame: number) => void }) {
  const { people, asking, setAsking } = work;
  const { open, said } = asksOf(work, goToFrame);
  if (open.length === 0 && said.length === 0) return null;
  const left = open.length > 0;
  return (
    <div className="asks">
      <button
        type="button" className="asks__button" data-left={left || undefined} aria-expanded={asking} aria-label={left ? `Confirm: ${open.length} to look at` : 'Confirmed'}
        data-tip={asking ? undefined : left ? 'What you can see is right or wrong' : 'See or undo what you confirmed'} onClick={() => setAsking(!asking)}
      >
        {left ? <>Confirm<b>{open.length}</b></> : <><Icon name="check" />Confirmed</>}
        <Icon name="down" />
      </button>
      {asking ? (
        <div className="asks__panel" role="group" aria-label="To confirm">
          {/* Said in the right bar otherwise. */}
          {people.error !== null && !work.display.right ? <p className="note" role="alert"><em>That did not work:</em> {people.error}</p> : null}
          {left ? (
            <ul className="doubts">
              {open.map((ask) => (
                <li key={ask.id}>
                  <p>{ask.text}</p>
                  <div className="actions">
                    {ask.acts.map((a) => <Button key={a.text} kind={a.quiet ? 'quiet' : 'plain'} disabled={people.busy} tip={a.tip} onClick={() => void a.does()}>{a.text}</Button>)}
                  </div>
                </li>
              ))}
            </ul>
          ) : null}
          {said.length > 0 ? (
            <ul className="asks__said">
              {said.map((s) => (
                <li key={s.name}>
                  <Icon name="check" /><span>{s.name}</span>
                  <Button kind="quiet" disabled={people.busy} onClick={() => void people.change(s.undo)}>Undo</Button>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
