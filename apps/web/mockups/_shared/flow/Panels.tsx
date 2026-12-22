/**
 * The two side panels, the same in every step: on the left what the step is
 * about (touches, people), on the right the details and the tools. The tools
 * are the ones the app has today.
 */
import { useState, type ReactNode } from 'react';
import {
  attackers, ball, ballGap, CHOSEN_FRAME, DISCLAIMER, distance, frameTime, lineX, LINE_TEXT, people, personOf, pitch, scene,
  sideOf, signed, steps, VERDICT_TEXT, type Kit, type Person,
} from '../data';
import { calibration, checks, found, partOf, plainName, touches } from './facts';
import type { Flow } from './use-flow';
import './panels.css';

export type KitColours = Readonly<Record<Kit, string>>;
interface Props {
  readonly flow: Flow;
  readonly kits: KitColours;
}

function Section({ title, children }: { readonly title: string; readonly children: ReactNode }) {
  return <section className="fl-section"><h2>{title}</h2>{children}</section>;
}
function Facts({ rows }: { readonly rows: readonly (readonly [string, ReactNode])[] }) {
  return <dl className="fl-facts">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>;
}
/** A few options side by side. */
function Choice({ label, options, onChange }: { readonly label: string; readonly options: readonly string[]; readonly onChange?: () => void }) {
  const [on, setOn] = useState(options[0]);
  return (
    <div className="fl-field">
      <span>{label}</span>
      <div className="fl-choice" role="group" aria-label={label}>
        {options.map((o) => (
          <button key={o} type="button" aria-pressed={o === on} onClick={() => { if (o !== on) { setOn(o); onChange?.(); } }}>{o}</button>
        ))}
      </div>
    </div>
  );
}
function Pick({ label, options, value, onChange }: { readonly label: string; readonly options: readonly string[]; readonly value?: string; readonly onChange?: () => void }) {
  return (
    <label className="fl-field">
      <span>{label}</span>
      <select key={value} defaultValue={value ?? options[0]} onChange={onChange}>{options.map((o) => <option key={o}>{o}</option>)}</select>
    </label>
  );
}
const Later = ({ children }: { readonly children: ReactNode }) => <button type="button" className="fl-button" data-later>{children}</button>;

const GROUPS: readonly (readonly [string, readonly Kit[]])[] = [['Attacking', ['gold']], ['Defending', ['keeper', 'blue']]];

function People({ flow, kits, note, groups = GROUPS, only }: Props & {
  readonly note: (p: Person) => ReactNode;
  readonly groups?: typeof GROUPS;
  readonly only?: (p: Person) => boolean;
}) {
  const current = flow.step === 'offside' ? flow.selected : flow.person;
  const early = flow.step === 'players';
  const order = (a: Person, b: Person) => (early ? plainName(a.key).localeCompare(plainName(b.key), 'en', { numeric: true }) : 0);
  return groups.map(([name, of]) => (
    <Section key={name} title={name}>
      <ul className="fl-list">
        {people.filter((p) => of.includes(p.kit)).sort(order).map((p) => (
          <li key={p.key}>
            <button type="button" aria-pressed={p.key === current} disabled={only && !only(p)} onClick={() => flow.setPerson(p.key)}>
              {early ? null : <i style={{ background: kits[p.kit] }} />}
              <span>{early ? plainName(p.key) : p.name}</span>
              <small>{note(p)}</small>
            </button>
          </li>
        ))}
      </ul>
    </Section>
  ));
}

/** The attacking end from above, with everyone where they stand. */
function PitchMap({ flow, kits }: Props) {
  const c = pitch.width / 2;
  const box = (depth: number, width: number) => <rect x={0} y={c - width / 2} width={depth} height={width} />;
  const withPeople = flow.at >= 2;
  return (
    <svg className="fl-map" viewBox="-3 13 46 50" role="img" aria-label="The pitch from above">
      <g className="fl-map__lines">
        <path d={`M0 0V${pitch.width}M0 0H60M0 ${pitch.width}H60`} />
        {box(pitch.penaltyAreaDepth, pitch.penaltyAreaWidth)}
        {box(pitch.goalAreaDepth, pitch.goalAreaWidth)}
        <rect x={-2} y={c - 3.66} width={2} height={7.32} />
      </g>
      {flow.step === 'offside' ? <path className="fl-map__offside" d={`M${lineX} 0V${pitch.width}`} /> : null}
      {withPeople ? people.map((p) => (
        <circle key={p.key} cx={p.x} cy={p.z} r={p.key === flow.person ? 1.35 : 1} fill={flow.step === 'players' ? '#dfe6ea' : kits[p.kit]} data-on={p.key === flow.person || undefined} onClick={flow.step === 'offside' ? undefined : () => flow.setPerson(p.key)}>
          <title>{flow.step === 'players' ? plainName(p.key) : p.name}</title>
        </circle>
      )) : null}
      {withPeople ? <circle className="fl-map__ball" cx={ball.x} cy={ball.z} r={0.6} /> : null}
    </svg>
  );
}

export function StepList({ flow, kits }: Props) {
  switch (flow.step) {
    case 'moment':
      return (
        <>
          <Section title="Passes and touches found">
            <ul className="fl-touches">
              {touches.map((t) => (
                <li key={t.n}>
                  <button type="button" data-later>
                    <img src={t.thumb} alt="" />
                    <span>{t.time}<small>{t.what}</small><small>{t.sure}% sure</small></span>
                  </button>
                </li>
              ))}
            </ul>
          </Section>
          <Section title="Find passes">
            <p className="fl-note">Searched 0:26 to 0:33. This pass was not among them, so it was chosen by hand.</p>
            <Later>Search another part</Later>
          </Section>
        </>
      );
    case 'pitch':
      return (
        <>
          <Section title="Fix the lines">
            <p className="fl-note">Drag on the frame along a painted line, or click a corner you know. The fit follows.</p>
            <Later>Draw along a line</Later>
            <Later>Place a corner</Later>
            <Later>Find the pitch again</Later>
          </Section>
          <Section title="About this pitch">
            <Pick label="Lines are for" options={['Football (soccer)', 'American football']} onChange={() => flow.change('the pitch')} />
            <Pick label="Pitch size" options={['105 × 70.0 m, measured', '105 × 68 m, standard', 'Enter the size']} onChange={() => flow.change('the pitch size')} />
            <Pick label="Line colour" options={['White', 'Pick from the frame']} onChange={() => flow.change('the line colour')} />
          </Section>
        </>
      );
    case 'players':
      return (
        <>
          <People flow={flow} kits={kits} groups={[[`${people.length} people`, ['gold', 'blue', 'keeper']]]} note={(p) => `${found.get(p.key)!.score}%`} />
          <Section title="Ball">
            <Facts rows={[['Found', `${Math.round((scene.selection.ball!.score ?? 0) * 100)}% sure`], ['Height', 'On the ground']]} />
            <Later>Move the ball</Later>
          </Section>
        </>
      );
    case 'teams':
      return <People flow={flow} kits={kits} note={(p) => partOf(p.key)} />;
    case 'bodies':
      return <People flow={flow} kits={kits} note={(p) => {
        const n = [...people].sort((a, b) => a.key.localeCompare(b.key)).indexOf(p);
        if (flow.building !== null) return n < flow.building ? 'Done' : n === flow.building ? 'Working' : 'Waiting';
        return flow.built ? `${checks.get(p.key)!.px.toFixed(1)} px off` : 'Not yet';
      }} />;
    default:
      return (
        <People flow={flow} kits={kits} only={(p) => attackers.some((a) => a.key === p.key)} note={(p) => {
          const a = attackers.find((x) => x.key === p.key);
          return a ? signed(a.cm) : ['Defender', 'Passer'].includes(partOf(p.key)) ? '' : partOf(p.key);
        }} />
      );
  }
}

function PersonFacts({ flow }: { readonly flow: Flow }) {
  const p = personOf(flow.person);
  const f = found.get(p.key)!;
  return <Facts rows={[['From the goal line', `${f.at[0].toFixed(1)} m`], ['From the far touchline', `${f.at[1].toFixed(1)} m`], ['Could be off by', `${f.within} cm`]]} />;
}

function Offside({ flow }: { readonly flow: Flow }) {
  const a = flow.attacker;
  const reach = Math.max(...a.parts.map((p) => Math.abs(p.cm)));
  return (
    <>
      <Section title={a.name}>
        <p className="fl-verdict" data-verdict={a.verdict}>{VERDICT_TEXT[a.verdict]}</p>
        <Facts rows={[['Margin', `${distance(a.cm)} ${sideOf(a.cm)}`], ['Uncertainty', `±${a.rangeCm} cm`], ['Chance of being beyond', a.chance], ['Measured at', a.part]]} />
      </Section>
      <Section title="Body parts">
        <ul className="fl-bars">
          {a.parts.slice(0, 6).map((p) => (
            <li key={p.name}><span>{p.name}</span><i><b style={{ width: `${(Math.abs(p.cm) / reach) * 100}%` }} /></i><span>{signed(p.cm)}</span></li>
          ))}
        </ul>
      </Section>
      <details className="fl-section">
        <summary>Uncertainty from</summary>
        <Facts rows={a.sources.filter((s) => s.cm > 0).map((s) => [s.name, `±${s.cm} cm`])} />
      </details>
      <details className="fl-section">
        <summary>Correct by hand</summary>
        <Pick label="Second-last opponent" options={people.filter((p) => p.kit !== 'gold').map((p) => p.name)} value="Defender 1" onChange={noop} />
        <Pick label="Measure everyone on" options={['Best available bodies', 'Hybrid bodies', 'Appearance bodies', 'Geometric bodies', 'Where they stand']} onChange={noop} />
        <Later>Move the line</Later>
        <Later>Move the ball</Later>
      </details>
      <p className="fl-note fl-section">Line {LINE_TEXT}. The ball is {ballGap.toFixed(1)} m behind it. {DISCLAIMER}</p>
    </>
  );
}
const noop = () => undefined;

export function StepDetails({ flow, kits }: Props) {
  const p = personOf(flow.person);
  const change = (what: string) => () => flow.change(what);
  const map = <Section title="From above"><PitchMap flow={flow} kits={kits} /></Section>;
  const person = (children: ReactNode) => <Section title={flow.step === 'players' ? plainName(p.key) : p.name}>{children}</Section>;
  switch (flow.step) {
    case 'moment':
      return (
        <>
          <Section title="When the ball was played">
            <p className="fl-verdict">{frameTime(flow.frame)}</p>
            <Facts rows={[['Frame', flow.frame], ['Chosen', flow.frame === CHOSEN_FRAME ? 'Yes, by hand' : 'No'], ['Video', scene.incident.video_file_name], ['Frame rate', '25 per second']]} />
            {flow.frame === CHOSEN_FRAME ? null : <Later>Use this frame instead</Later>}
          </Section>
          <Section title="How to choose">
            <p className="fl-note">Step to the first frame where the ball leaves the passer’s foot. One frame is 0.04 s, and a sprinting player covers about 30 cm in it.</p>
          </Section>
          <Section title="Marks">
            <p className="fl-note">Optional: mark the ball or the passer’s foot to find this frame again.</p>
            <Later>Add a mark</Later>
          </Section>
        </>
      );
    case 'pitch':
      return (
        <>
          <Section title="Pitch and camera">
            <p className="fl-check"><strong>{calibration.rating}</strong>{calibration.why}</p>
            <Facts rows={[
              ['Markings used', calibration.markings],
              ['Lines are off by', `${calibration.linePx} px`],
              ['Worst corner', `${calibration.landmarkPx} px`],
              ...steps[1].facts.slice(1),
            ]} />
          </Section>
          {map}
        </>
      );
    case 'players':
      return (
        <>
          {person(
            <>
              <PersonFacts flow={flow} />
              <Pick label="This is a" options={['Player', 'Goalkeeper', 'Referee', 'Someone else']} value={p.kit === 'keeper' ? 'Goalkeeper' : 'Player'} onChange={change('who is who')} />
              <Later>Move where they stand</Later>
              <Later>Remove this person</Later>
            </>,
          )}
          {map}
          <Section title="Someone missing?"><Later>Add a person</Later></Section>
        </>
      );
    case 'teams':
      return (
        <>
          <Section title="The attack">
            <Choice label="Attacking team" options={['Gold', 'Blue']} onChange={change('the attacking team')} />
            <Choice label="Attacking towards" options={['Left goal', 'Right goal']} onChange={change('the direction')} />
          </Section>
          {person(
            <>
              <Pick label="Team" options={['Gold', 'Blue', 'Neither']} value={p.kit === 'gold' ? 'Gold' : 'Blue'} onChange={change('a team')} />
              <Pick label="Part in this" options={['Passer', 'Attacker', 'Defender', 'Second-last opponent', 'Last opponent', 'Not involved']} value={partOf(p.key)} onChange={change('a player’s part')} />
            </>,
          )}
          {map}
        </>
      );
    case 'bodies': {
      const c = checks.get(p.key)!;
      const most = Math.max(...c.regions.map((r) => r.px));
      return (
        <>
          <Section title="Rebuild in 3D">
            {flow.building !== null ? (
              <>
                <p className="fl-note" role="status">{flow.building} of {people.length} people rebuilt</p>
                <progress className="fl-progress" max={people.length} value={flow.building} aria-label="People rebuilt" />
                <button type="button" className="fl-button" onClick={flow.stop}>Stop</button>
              </>
            ) : (
              <>
                <Pick label="Method" options={['Hybrid, recommended', 'Appearance', 'Geometric']} onChange={change('the body method')} />
                <Pick label="Who" options={['Everyone in the picture', 'Passer, attackers and defenders']} />
                {flow.built ? <button type="button" className="fl-button" onClick={flow.build}>Rebuild again</button> : <p className="fl-note">The 3D view opens as soon as this is done.</p>}
              </>
            )}
          </Section>
          {flow.built && flow.building === null ? (
            <>
              {person(<Facts rows={[['Matches the video', 'Yes'], ['Typically off by', `${c.px.toFixed(1)} px`], ['Outline overlap', `${c.silhouette}%`]]} />)}
              <Section title="Off by, per body part">
                <ul className="fl-bars" data-plain>
                  {c.regions.map((r) => <li key={r.name}><span>{r.name}</span><i><b style={{ width: `${(r.px / most) * 100}%` }} /></i><span>{r.px.toFixed(1)} px</span></li>)}
                </ul>
              </Section>
            </>
          ) : null}
        </>
      );
    }
    default:
      return <Offside flow={flow} />;
  }
}

/** Shown over a step whose inputs have changed since. */
export function StaleNote({ flow }: { readonly flow: Flow }) {
  if (!flow.isStale || (flow.building !== null && flow.step === 'bodies')) return null;
  if (flow.building !== null) {
    return <div className="fl-stale" role="status"><p>Rebuilding in 3D, {flow.building} of {people.length} people</p><button type="button" onClick={flow.stop}>Stop</button></div>;
  }
  return (
    <div className="fl-stale" role="status">
      <p>You changed {flow.stale!.what}, so {flow.current.name} is out of date.</p>
      <button type="button" onClick={flow.refresh}>{flow.redo}</button>
    </div>
  );
}
