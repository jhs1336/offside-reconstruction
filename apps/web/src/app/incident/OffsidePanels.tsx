/** The Offside step: the answer, what it rests on, and changing it by hand. */
import { SOURCE_LABEL } from '../../offside/margins';
import {
  ELIGIBLE_PARTS, setBoundary, setMeasuredBodies, setMeasuredPart, setSecondLast,
  type AttackerMargin, type EligiblePart, type MeasuredBodies, type OpponentPosition,
} from '../../offside/offside-api';
import { chanceText } from '../../offside/margins';
import { BALL_KEY } from '../../selection/selection';
import type { ScenePerson } from '../../selection/selection-api';
import { distance, plusMinus, sentence, sideOf, signed, verdictOf } from '../format';
import { badgeOf } from '../people';
import { Alert, Button, Facts, Fold, IconButton, NumberField, Section, Setting } from '../ui/controls';
import { Badge, FromAbove, Sides, zoomTo } from './parts';
import { Basis } from './Basis';
import { Decide } from './Decide';
import { Checks, Doubts } from './Doubts';
import { EarlierAnswers, MadeWith, Ran } from './Past';
import { Counts, partWords, shortPart } from './PeoplePanels';
import { stepIndex } from './steps';
import type { WorkProps } from './work';

/** 95% of the time within: the calculation gives one standard deviation. */
const RANGE = 1.96;
const depth = (o: OpponentPosition) => `${o.goal_distance_m.toFixed(2)} m`;

export function OffsideList({ work }: WorkProps) {
  const { margins, sides, opponents } = work;
  const attacking = [...(sides?.attacking ?? [])].sort((a, b) => (margins.get(b.key)?.margin_m ?? -Infinity) - (margins.get(a.key)?.margin_m ?? -Infinity));
  // From the goal line, as the line itself is found: the last opponent first.
  const defending = [...(sides?.defending ?? [])].sort((a, b) => (opponents.get(a.key)?.goal_distance_m ?? Infinity) - (opponents.get(b.key)?.goal_distance_m ?? Infinity));
  return (
    <Sides
      work={work}
      attacking={attacking}
      defending={defending}
      note={(p: ScenePerson) => {
        const a = margins.get(p.key);
        return a ? signed(a.margin_m) : shortPart(work, p);
      }}
    />
  );
}

/** The margin to scale: the line, the estimate, and how far off it could be. */
export function Scale({ a, kind = 'scale' }: { readonly a: AttackerMargin; readonly kind?: string }) {
  const range = a.uncertainty.range_m;
  const [low, high] = [a.margin_m - range, a.margin_m + range];
  const pad = Math.max(0.05, (Math.max(high, 0) - Math.min(low, 0)) * 0.1);
  const from = Math.min(low, 0) - pad;
  const span = Math.max(high, 0) + pad - from;
  const at = (m: number) => `${((m - from) / span) * 100}%`;
  // By the line the two names would lie over each other: the range is then named at its far end.
  const close = Math.abs(a.margin_m) / span < 0.24;
  return (
    <div className={kind} role="img" aria-label={`Most likely ${distance(a.margin_m)} ${sideOf(a.margin_m)}; between ${signed(low)} and ${signed(high)}`}>
      <i className={`${kind}__range`} style={{ left: at(low), right: `calc(100% - ${at(high)})` }} />
      <i className={`${kind}__mark`} style={{ left: at(a.margin_m) }} />
      <i className={`${kind}__line`} style={{ left: at(0) }} />
      <span style={{ left: at(0) }}>Line</span>
      <span data-end={close || undefined} style={{ left: at(close ? high : a.margin_m) }}>{plusMinus(range)}</span>
    </div>
  );
}

function measuredOn(a: AttackerMargin): string {
  if (a.geometry === 'ground' && a.leading.point.origin !== 'marked') return 'where they stand';
  return a.leading.point.part;
}
function Result({ work, a }: WorkProps & { readonly a: AttackerMargin }) {
  const p = work.byKey.get(a.key);
  // Said by the doubts already, where it keeps them from having a verdict.
  const lower = work.line?.complete === false && !a.doubts?.length;
  return (
    <section className="section result" data-verdict={a.classification}>
      <header>
        {p ? <Badge text={badgeOf(p)} paint={work.paint(p)} /> : null}
        <h2>{work.nameOf(a.key)}</h2>
        <IconButton icon="target" label="Zoom to them on the footage" onClick={() => zoomTo(work, a.key)} />
      </header>
      <p>{verdictOf(a)}</p>
      <strong>{distance(a.margin_m)}<small>{sideOf(a.margin_m)}</small></strong>
      <Scale a={a} />
      <Facts rows={[
        p && /receiver/i.test(partWords(work, p)) ? ['In this pass', partWords(work, p)] : null,
        a.chance_beyond !== null ? ['Chance of being offside', chanceText(a.chance_beyond)] : null,
        ['Decided by', measuredOn(a)],
      ]} />
      {lower ? <p className="note"><em>The line may be nearer the goal:</em> {work.inputs?.ball == null ? 'the ball was not found.' : 'the second-last opponent is not known.'}</p> : null}
      {a.arm_beyond_m !== null && a.arm_beyond_m > 0 ? <p className="note">An arm reaches {distance(a.arm_beyond_m)} further. Arms do not count.</p> : null}
    </section>
  );
}
function Opponent({ work, o }: WorkProps & { readonly o: OpponentPosition }) {
  const p = work.byKey.get(o.key);
  return (
    <section className="section result">
      <header>
        {p ? <Badge text={badgeOf(p)} paint={work.paint(p)} /> : null}
        <h2>{work.nameOf(o.key)}</h2>
        <IconButton icon="target" label="Zoom to them on the footage" onClick={() => zoomTo(work, o.key)} />
      </header>
      <p>{(p && partWords(work, p)) || 'Defending'}</p>
      <Facts rows={[
        ['From the goal line', depth(o)],
        ['Could be off by', plusMinus(o.sigma_m * RANGE)],
        ['Measured at', o.geometry === 'ground' ? 'where they stand' : o.goal_side.part],
        work.line ? ['From the line', signed(o.attack_x_m - work.line.attack_x_m)] : null,
      ]} />
      {p ? <Counts work={work} p={p} /> : null}
    </section>
  );
}
/** A defending player who does not count for the line, and why. */
function LeftOut({ work, p }: WorkProps & { readonly p: ScenePerson }) {
  return (
    <section className="section result">
      <header>
        <Badge text={badgeOf(p)} paint={work.paint(p)} />
        <h2>{work.nameOf(p.key)}</h2>
        <IconButton icon="target" label="Zoom to them on the footage" onClick={() => zoomTo(work, p.key)} />
      </header>
      <p>Not counted</p>
      <Counts work={work} p={p} />
    </section>
  );
}

const BODIES: Readonly<Record<MeasuredBodies, string>> = { hybrid: 'Hybrid bodies', appearance: 'Appearance bodies', geometric: 'Geometric bodies', none: 'Where they stand' };
const NUDGES = [-0.1, -0.01, 0.01, 0.1] as const;

/** Folded away: placing things by eye is usually less exact than the calculation. */
function ByHand({ work, a }: WorkProps & { readonly a: AttackerMargin | null }) {
  const { offside, inputs, line, people, id, tool, setTool } = work;
  if (offside === null || inputs?.attack == null) return null;
  const { choices } = offside;
  const { attack } = inputs;
  const send = (request: Parameters<typeof people.change>[0]) => void people.change(request);
  const part = a === null ? null : (choices.parts.find((x) => x.key === a.key) ?? null);
  const place = (fromGoal: number) => send(() => setBoundary(id, { x_m: Number((attack.goal_line_x_m - attack.sign * fromGoal).toFixed(4)) }));
  return (
    <Fold title="Correct by hand">
      <p className="note">Only for what you can see is wrong. The app’s own answer is kept beside yours.</p>
      <Setting
        label="Second-last opponent"
        value={choices.second_last ?? ''}
        options={[['', `Found: ${work.nameOf(offside.automatic?.inputs.second_last?.key ?? inputs.second_last?.key ?? null)}`], ...inputs.opponents.map((o) => [o.key, `${work.nameOf(o.key)}, ${depth(o)}`] as const)]}
        disabled={people.busy}
        onChange={(v) => send(() => setSecondLast(id, v === '' ? null : v))}
      />
      <Setting
        label="Measured on"
        value={choices.bodies ?? ''}
        options={[['', 'The best bodies'], ...offside.available_bodies.map((b) => [b, BODIES[b]] as const), ['none', BODIES.none]]}
        disabled={people.busy}
        onChange={(v) => send(() => setMeasuredBodies(id, v === '' ? null : (v as MeasuredBodies)))}
      />
      {a !== null ? (
        <>
          <Setting
            label={`${work.nameOf(a.key)} at`}
            value={part?.part ?? ''}
            options={[['', part === null ? `Found: ${a.leading.point.part}` : 'What was found'], ...ELIGIBLE_PARTS.map((x) => [x, sentence(x)] as const)]}
            disabled={people.busy}
            onChange={(v) => {
              if (v === '') send(() => setMeasuredPart(id, a.key, null));
              // Without a body there is no such part to take: it has to be marked.
              else if (a.geometry === 'ground') setTool({ id: 'part', key: a.key, part: v as EligiblePart });
              else send(() => setMeasuredPart(id, a.key, { part: v as EligiblePart }));
            }}
          />
          <div className="actions">
            <Button onClick={() => setTool({ id: 'part', key: a.key, part: part?.part ?? ELIGIBLE_PARTS.find((x) => x === a.leading.point.part) ?? 'left foot' })}>Mark that part</Button>
            <Button onClick={() => setTool({ id: 'ball' })}>{inputs.ball === null ? 'Place the ball' : 'Move the ball'}</Button>
          </div>
        </>
      ) : null}
      {line !== null ? (
        <>
          <div className="setting setting--line">
            <span>Offside Line, from the goal</span>
            <NumberField label="The line, metres from the goal line" value={line.goal_distance_m} disabled={people.busy} onSet={(m) => m !== null && place(m)} />
          </div>
          <div className="nudges" role="group" aria-label="Move the line towards the goal or away from it">
            {NUDGES.map((by) => (
              <button key={by} type="button" disabled={people.busy} data-tip={by > 0 ? 'Towards the goal' : 'Away from the goal'} onClick={() => place(Math.max(0, line.goal_distance_m - by))}>{by > 0 ? '+' : '−'}{Math.abs(by * 100).toFixed(0)} cm</button>
            ))}
          </div>
          <div className="actions">
            <Button onClick={() => setTool(tool?.id === 'boundary' ? null : { id: 'boundary' })}>Click a spot it goes through</Button>
            {choices.boundary_x_m !== null ? <Button kind="quiet" disabled={people.busy} onClick={() => send(() => setBoundary(id, null))}>Undo</Button> : null}
          </div>
        </>
      ) : null}
    </Fold>
  );
}

/** With anything corrected: what the app itself says, beside it. */
function Own({ work, a }: WorkProps & { readonly a: AttackerMargin | null }) {
  const automatic = work.offside?.automatic ?? null;
  // With everyone placed by hand there is nothing of the app's own to compare with.
  if (automatic === null || work.offside === null || work.selection?.people.every((p) => p.origin === 'manual')) return null;
  const theirs = automatic.result?.attackers.find((x) => x.key === a?.key);
  const words = (x: AttackerMargin | undefined | null) => (x ? `${signed(x.margin_m)}, ${plusMinus(x.uncertainty.range_m)}` : 'not measured');
  return (
    <Section title="With your changes">
      <Facts rows={[
        ['Without them', words(theirs)],
        ['With them', words(a)],
      ]} />
      <ul className="changes">{work.offside.corrections.map((c) => <li key={`${c.kind}-${c.key ?? ''}`}>{work.say(c.text)}</li>)}</ul>
    </Section>
  );
}

/** `onReport`: make the page of what was decided, and save it. */
export function OffsideDetails({ work, onReport }: WorkProps & { readonly onReport: (about: string) => Promise<void> }) {
  const { result, inputs, line, current, margins, opponents, attacker: a, scene } = work;
  if (result === null || inputs === null) {
    if (scene.error !== null && !scene.busy) return <Section><Alert tone="bad" title="The answer could not be worked out"><p>{scene.error}</p><Button onClick={scene.reload}>Try again</Button></Alert></Section>;
    return <Section><p className="note">{scene.busy ? 'Working it out.' : (work.offside?.reason ?? 'There is no answer yet.')}</p></Section>;
  }
  const opponent = current !== null && !margins.has(current) ? (opponents.get(current) ?? null) : null;
  const leftOut = current !== null && [...inputs.off_pitch, ...(inputs.not_counted ?? [])].includes(current) ? (work.byKey.get(current) ?? null) : null;
  const passer = work.selection?.members.find((m) => m.role === 'passer');
  const aBody = a?.parts.slice(0, 8) ?? [];
  const values = [0, ...aBody.map((p) => p.margin_m)];
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const at = (m: number) => `${((m - low) / Math.max(0.01, high - low)) * 100}%`;
  const ball = inputs.ball;
  const gap = line === null || ball === null ? null : line.attack_x_m - ball.attack_x_m;
  const cautions = result.cautions.filter((c) => c !== line?.reason);
  const about = [
    line !== null ? `The line is ${line.goal_distance_m.toFixed(2)} m from the goal line, ${line.set_by === 'user' ? 'where you put it' : line.set_by === 'ball' ? 'at the ball' : `at ${work.nameOf(line.key)}${opponents.get(line.key ?? '')?.geometry === 'ground' ? '' : `, ${opponents.get(line.key ?? '')?.goal_side.part ?? ''}`}`}.` : '',
    gap !== null && line?.set_by !== 'ball' ? `The ball was ${distance(gap)} ${gap >= 0 ? 'further from the goal' : 'nearer the goal'}.` : '',
    passer ? `${work.nameOf(passer.key)} is taken as the passer.` : '',
    (inputs.not_counted ?? []).length > 0 ? `Not counted, as you said: ${(inputs.not_counted ?? []).map(work.nameOf).join(', ')}.` : '',
  ].filter((text) => text !== '').join(' ');
  const sources = (a?.uncertainty.components ?? []).filter((c) => c.sigma_m * RANGE >= 0.005);
  return (
    <>
      {work.people.error ? <Section><Alert tone="bad" title="That did not work"><p>{work.people.error}</p></Alert></Section> : null}
      {opponent !== null ? <Opponent work={work} o={opponent} />
        : leftOut !== null ? <LeftOut work={work} p={leftOut} />
        : current === BALL_KEY && ball !== null ? (
          <section className="section result">
            <header><i className="ball" /><h2>Ball</h2><IconButton icon="target" label="Zoom to it on the footage" onClick={() => zoomTo(work, BALL_KEY)} /></header>
            <Facts rows={[['From the goal line', `${ball.goal_distance_m.toFixed(2)} m`], ['Height', `${ball.height_m.toFixed(2)} m`]]} />
          </section>
        ) : a !== null ? <><Result work={work} a={a} /><Doubts work={work} a={a} /><Checks work={work} a={a} /></> : (
          <Section>
            <Alert title="Not enough for an answer">
              <p>{line === null ? 'There is no line to measure to: no opponent and no ball were found.' : 'There is nobody to measure: nobody in the attacking team is in view, but for whoever passes.'}</p>
              <div className="actions">
                {ball === null ? <Button onClick={() => work.setTool({ id: 'ball' })}>Place the ball</Button> : null}
                <Button onClick={() => work.goTo(stepIndex('players'))}>Add people</Button>
                {line === null ? null : <Button onClick={() => work.goTo(stepIndex('teams'))}>Go to Teams</Button>}
              </div>
            </Alert>
          </Section>
        )}
      {opponent === null && leftOut === null && a !== null && aBody.length > 1 ? (
        <Section title="Every body part">
          <ul className="amounts">
            {aBody.map((p) => (
              <li key={p.point.part} data-unsure={p.point.confidence === 'low' || undefined} data-tip={p.point.confidence === 'low' ? 'Hidden or guessed: less sure' : undefined}>
                <span>{p.point.part}</span><i><u style={{ left: at(0) }} /><b style={{ left: at(p.margin_m) }} /></i><span>{signed(p.margin_m)}</span>
              </li>
            ))}
          </ul>
        </Section>
      ) : null}
      <Own work={work} a={a} />
      {a !== null && opponent === null && leftOut === null ? <Decide work={work} a={a} onReport={onReport} /> : null}
      {sources.length && a !== null ? (
        <Fold title="Where the ± comes from">
          <Facts rows={sources.map((c) => [SOURCE_LABEL[c.source], `±${Math.round(c.sigma_m * RANGE * 100)} cm`] as const)} />
          <p className="note">Each for 95% of the time. They partly cancel out, so together they are less than their sum.</p>
        </Fold>
      ) : null}
      <ByHand work={work} a={a} />
      <Basis work={work} />
      <EarlierAnswers work={work} />
      <MadeWith work={work} />
      <Ran work={work} />
      {cautions.length > 0 || about !== '' ? (
        <Section>
          {cautions.map((c) => <p key={c} className="note"><em>{work.say(c)}</em></p>)}
          {about !== '' ? <p className="note">{about}</p> : null}
        </Section>
      ) : null}
      <FromAbove work={work} />
    </>
  );
}
