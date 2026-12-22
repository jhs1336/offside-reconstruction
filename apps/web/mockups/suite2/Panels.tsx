/** The side bars: on the left what the step is about, on the right the details of what is picked. */
import { useEffect, type ReactNode } from 'react';
import {
  attackers, ballGap, CHOSEN_FRAME, DISCLAIMER, distance, frameTime, lineX, people, personOf, sideOf, signed, steps, VERDICT_TEXT,
  type Attacker, type Person,
} from '../_shared/data';
import { calibration, checks, found, partOf, plainName, touches } from '../_shared/flow/facts';
import type { Flow } from '../_shared/flow/use-flow';
import { Badge, Facts, Fold, Icon, IconButton, Section, Setting } from './controls';
import { ballAt } from './Frames';
import { foundMarkings } from './markings';
import { CloseUp } from './Picture';
import { PitchMap } from './PitchMap';
import { byNumber, type KitColours, type Ui } from './use-ui';

interface Props {
  readonly flow: Flow;
  readonly ui: Ui;
  readonly kits: KitColours;
}

function People({ flow, ui, kits, of, note, only }: Props & {
  readonly of: readonly Person[];
  readonly note?: (p: Person) => ReactNode;
  readonly only?: (p: Person) => boolean;
}) {
  // A row that is picked elsewhere comes into view.
  useEffect(() => {
    document.querySelector('.s2-row[aria-pressed="true"]')?.scrollIntoView({ block: 'nearest' });
  }, [ui.current]);
  return (
    <ul className="s2-rows">
      {of.map((p) => (
        <li key={p.key}>
          <button
            type="button"
            className="s2-row"
            aria-pressed={p.key === ui.current}
            data-hover={p.key === ui.hover || undefined}
            disabled={only && !only(p)}
            onClick={() => flow.setPerson(p.key)}
            onPointerEnter={() => ui.setHover(p.key)}
            onPointerLeave={() => ui.setHover(null)}
          >
            <Badge who={p.key} kits={kits} />
            <span>{ui.nameOf(p.key)}</span>
            <small>{note?.(p)}</small>
          </button>
        </li>
      ))}
    </ul>
  );
}
const attacking = byNumber.filter((p) => p.kit === 'gold');
const defending = byNumber.filter((p) => p.kit !== 'gold');
const part = (p: Person) => (['Attacker', 'Defender'].includes(partOf(p.key)) ? '' : partOf(p.key));

export function StepList(props: Props) {
  const { flow, ui } = props;
  const teams = (note: (p: Person) => ReactNode, only?: (p: Person) => boolean, order = attacking) => (
    <>
      <Section title="Attacking"><People {...props} of={order} note={note} only={only} /></Section>
      <Section title="Defending"><People {...props} of={defending} note={note} only={only} /></Section>
    </>
  );
  switch (flow.step) {
    case 'moment':
      return (
        <Section title="Found in 0:26 to 0:33" aside={<IconButton icon="search" label="Search another part" later />}>
          <ul className="s2-touches">
            {touches.map((t) => (
              <li key={t.n}>
                <button type="button" data-later>
                  <img src={t.thumb} alt="" />
                  <span><b>{t.time}</b>{t.what}<small>{t.sure}% sure</small></span>
                </button>
              </li>
            ))}
          </ul>
          <p className="s2-note">The pass at {frameTime(CHOSEN_FRAME)} was not found. It was chosen by hand.</p>
        </Section>
      );
    case 'pitch':
      return (
        <>
          <Section title="Lines found" aside={<span className="s2-count">{foundMarkings.length}</span>}>
            <ul className="s2-rows">
              {foundMarkings.map((m) => (
                <li key={m.id}>
                  <button type="button" className="s2-row" data-hover={ui.marking === m.id || undefined} onPointerEnter={() => ui.setMarking(m.id)} onPointerLeave={() => ui.setMarking(null)} onFocus={() => ui.setMarking(m.id)} onBlur={() => ui.setMarking(null)}>
                    <span>{m.name}</span>
                    <small>{m.px!.toFixed(1)} px</small>
                  </button>
                </li>
              ))}
            </ul>
          </Section>
          <Section title="Lines you drew">
            {ui.lines.length === 0 ? (
              <p className="s2-note">None. If a found line is off, draw along the painted one and the pitch follows it.</p>
            ) : (
              <ul className="s2-rows">
                {ui.lines.map((l, i) => (
                  <li key={l.id} className="s2-row s2-row--own"><span>Line {i + 1}</span><IconButton icon="remove" label={`Remove line ${i + 1}`} tip="Remove" onClick={() => ui.removeLine(l.id)} /></li>
                ))}
              </ul>
            )}
          </Section>
        </>
      );
    case 'players':
      return (
        <Section title="People" aside={<IconButton icon="plus" label="Add someone who was missed" later />}>
          <People {...props} of={byNumber} note={(p) => (found.get(p.key)!.score < 75 ? <em>Check</em> : '')} />
          <div className="s2-row s2-row--own"><i className="s2-ball" /><span>Ball</span><small>On the ground</small></div>
        </Section>
      );
    case 'teams':
      return teams(part);
    case 'bodies': {
      const order = people.map((p) => p.key).sort();
      return teams((p) => {
        const n = order.indexOf(p.key);
        if (flow.building !== null) return n < flow.building ? <Icon name="check" /> : n === flow.building ? 'Working' : '';
        return flow.built ? `${checks.get(p.key)!.px.toFixed(1)} px` : '';
      });
    }
    default: {
      const margin = (p: Person) => attackers.find((a) => a.key === p.key)?.cm;
      return teams(
        (p) => (margin(p) === undefined ? part(p) : signed(margin(p)!)),
        (p) => margin(p) !== undefined,
        [...attacking].sort((a, b) => (margin(b) ?? -Infinity) - (margin(a) ?? -Infinity)),
      );
    }
  }
}

/** Who is picked: them in the footage, their name (yours to change), and what can be done with them. */
function Who({ flow, ui, kits, children }: Props & { readonly children?: ReactNode }) {
  const p = personOf(ui.current);
  const { x, y, w, h } = p.box;
  return (
    <section className="s2-section s2-who">
      <CloseUp flow={flow} ui={ui} kits={kits} step={flow.overlay === 'bodies' ? 'bodies' : 'moment'} around={[x + w / 2, y + h / 2, h * 2.5]} label={`${ui.nameOf(p.key)}, enlarged`} />
      <header>
        <Badge who={p.key} kits={kits} />
        <input key={p.key} aria-label="Name" defaultValue={ui.nameOf(p.key)} placeholder={plainName(p.key)} spellCheck={false} data-tip="Change the name" onChange={(e) => ui.rename(p.key, e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }} />
        <IconButton icon="target" label="Zoom to them on the footage" onClick={() => ui.setZoomTo({ key: p.key })} />
        {flow.step === 'players' ? (
          <>
            <IconButton icon="move" label="Move where they stand" later />
            <IconButton icon="remove" label="Not a person: remove" later />
          </>
        ) : null}
      </header>
      {children}
    </section>
  );
}

const STEP = 1 / 25;
function Moment({ flow, ui, kits }: Props) {
  const off = flow.frame - CHOSEN_FRAME;
  return (
    <>
      <Section>
        <CloseUp flow={flow} ui={ui} kits={kits} step="moment" around={[ballAt(flow.frame)[0] - 12, ballAt(flow.frame)[1] - 20, 170]} label="The ball, enlarged" />
        <div className="s2-time">
          <strong>{frameTime(flow.frame)}</strong>
          <span data-chosen={off === 0 || undefined}>{off === 0 ? <><Icon name="check" />Chosen</> : `${Math.abs(off)} ${Math.abs(off) === 1 ? 'frame' : 'frames'} ${off < 0 ? 'before' : 'after'}`}</span>
        </div>
        <p className="s2-note">Choose the first frame where the ball leaves the passer’s foot. Someone sprinting covers about {Math.round(8 * STEP * 10) * 10} cm in one frame.</p>
        {off === 0 ? null : (
          <div className="s2-actions">
            <button type="button" className="s2-button" data-later>Use this frame</button>
            <button type="button" className="s2-button s2-button--quiet" onClick={() => flow.setFrame(CHOSEN_FRAME)}>Back to {frameTime(CHOSEN_FRAME)}</button>
          </div>
        )}
      </Section>
      {ui.marks.length > 0 ? (
        <Section title="Marks">
          <ul className="s2-rows">
            {ui.marks.map((m, i) => (
              <li key={m.id} className="s2-row s2-row--own"><span>Mark {i + 1}</span><small>{frameTime(m.frame)}</small><IconButton icon="remove" label={`Remove mark ${i + 1}`} tip="Remove" onClick={() => ui.removeMark(m.id)} /></li>
            ))}
          </ul>
        </Section>
      ) : null}
      <Section title="Video"><Facts rows={[['File', 'leicester_60s.mkv'], ['Frame', flow.frame], ['Frame rate', '25 per second']]} /></Section>
    </>
  );
}

/** The margin to scale: the line, the estimate, and how far off it could be. */
function Scale({ a }: { readonly a: Attacker }) {
  const [low, high] = [a.cm - a.rangeCm, a.cm + a.rangeCm];
  const pad = (Math.max(high, 0) - Math.min(low, 0)) * 0.1;
  const from = Math.min(low, 0) - pad;
  const span = Math.max(high, 0) + pad - from;
  const at = (cm: number) => `${((cm - from) / span) * 100}%`;
  return (
    <div className="s2-scale" role="img" aria-label={`Most likely ${distance(a.cm)} ${sideOf(a.cm)}; between ${distance(low)} and ${distance(high)}`}>
      <i className="s2-scale__range" style={{ left: at(low), right: `calc(100% - ${at(high)})` }} />
      <i className="s2-scale__mark" style={{ left: at(a.cm) }} />
      <i className="s2-scale__line" style={{ left: at(0) }} />
      <span style={{ left: at(0) }}>Line</span>
      <span style={{ left: at(a.cm) }}>±{a.rangeCm} cm</span>
    </div>
  );
}

function Offside({ flow, ui, kits }: Props) {
  const a = flow.attacker;
  const values = [0, ...a.parts.map((p) => p.cm)];
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const at = (cm: number) => `${((cm - low) / (high - low)) * 100}%`;
  return (
    <>
      <section className="s2-section s2-result" data-verdict={a.verdict}>
        <header><Badge who={a.key} kits={kits} /><h2>{ui.nameOf(a.key)}</h2><IconButton icon="target" label="Zoom to them on the footage" onClick={() => ui.setZoomTo({ key: a.key })} /></header>
        <p>{VERDICT_TEXT[a.verdict]}</p>
        <strong>{distance(a.cm)}<small>{sideOf(a.cm)}</small></strong>
        <Scale a={a} />
        <Facts rows={[['Chance of being beyond', a.chance], ['Decided by', a.part]]} />
      </section>
      <Section title="Every body part">
        <ul className="s2-parts">
          {a.parts.slice(0, 8).map((p) => (
            <li key={p.name}><span>{p.name}</span><i><u style={{ left: at(0) }} /><b style={{ left: at(p.cm) }} /></i><span>{signed(p.cm)}</span></li>
          ))}
        </ul>
      </Section>
      <Fold title="Where the ± comes from"><Facts rows={a.sources.filter((s) => s.cm > 0).map((s) => [s.name, `±${s.cm} cm`])} /></Fold>
      <Fold title="Correct by hand">
        <Setting label="Second-last opponent" options={defending.map((p) => ui.nameOf(p.key))} value={ui.nameOf('det_006')} />
        <Setting label="Measured on" options={['Best bodies', 'Hybrid', 'Appearance', 'Geometric', 'Where they stand']} />
        <div className="s2-actions">
          <button type="button" className="s2-button" data-later>Move the line</button>
          <button type="button" className="s2-button" data-later>Move the ball</button>
        </div>
      </Fold>
      <p className="s2-section s2-note">The line is {lineX.toFixed(2)} m from the goal line, at {ui.nameOf('det_006')}’s right foot. The ball was {ballGap.toFixed(1)} m behind it. {DISCLAIMER}</p>
    </>
  );
}

export function StepDetails(props: Props) {
  const { flow, ui } = props;
  const p = personOf(ui.current);
  const f = found.get(p.key)!;
  const change = (what: string) => () => flow.change(what);
  const map = <Section title="From above"><PitchMap {...props} /></Section>;
  switch (flow.step) {
    case 'moment':
      return <Moment {...props} />;
    case 'pitch':
      return (
        <>
          <Section>
            <div className="s2-check-note"><strong>{calibration.rating}</strong><p>Some markings do not line up with the fit. Compare the blue lines with the painted ones before you go on.</p></div>
          </Section>
          {map}
          <Section title="This pitch">
            <Setting label="Type" options={['Football (soccer)', 'American football']} onChange={change('the type of pitch')} />
            <Setting label="Size" options={['105 × 70 m, measured', '105 × 68 m, standard', 'Enter the size']} onChange={change('the pitch size')} />
            <Setting label="Line colour" options={['White', 'Pick from the frame']} onChange={change('the line colour')} />
          </Section>
          <Section title="Camera"><Facts rows={steps[1].facts.slice(1)} /></Section>
        </>
      );
    case 'players':
      return (
        <>
          <Who {...props}>
            {f.score < 75 ? <p className="s2-note"><em>Check:</em> only {f.score}% sure this is a person.</p> : null}
            <Setting label="This is a" options={['Player', 'Goalkeeper', 'Referee', 'Someone else']} value={p.kit === 'keeper' ? 'Goalkeeper' : 'Player'} onChange={change('who is who')} />
            <Facts rows={[['From the goal line', `${f.at[0].toFixed(1)} m`], ['From the far touchline', `${f.at[1].toFixed(1)} m`], ['Could be off by', `${f.within} cm`]]} />
          </Who>
          {map}
        </>
      );
    case 'teams':
      return (
        <>
          <Who {...props}>
            <Setting label="Team" options={['Gold', 'Blue', 'Neither']} value={p.kit === 'gold' ? 'Gold' : 'Blue'} onChange={change('a team')} />
            <Setting label="Part in this" options={['Passer', 'Attacker', 'Defender', 'Second-last opponent', 'Last opponent', 'Not involved']} value={partOf(p.key)} onChange={change('a player’s part')} />
          </Who>
          <Section title="The attack">
            <Setting label="Attacking team" options={['Gold', 'Blue']} onChange={change('the attacking team')} />
            <Setting label="Towards" options={['Left goal', 'Right goal']} onChange={change('the direction')} />
          </Section>
          {map}
        </>
      );
    case 'bodies': {
      const c = checks.get(p.key)!;
      const most = Math.max(...c.regions.map((r) => r.px));
      if (flow.building !== null) {
        return (
          <Section title="Rebuilding in 3D" aside={<span className="s2-count" role="status">{flow.building} of {people.length}</span>}>
            <progress className="s2-progress" max={people.length} value={flow.building} aria-label="People rebuilt" />
            <button type="button" className="s2-button s2-button--quiet" onClick={flow.stop}>Stop</button>
          </Section>
        );
      }
      const how = (
        <Section title="How they are rebuilt" aside={flow.built ? <IconButton icon="redo" label="Rebuild everyone again" onClick={flow.build} /> : null}>
          <Setting label="Method" options={['Hybrid', 'Appearance', 'Geometric']} onChange={change('the body method')} />
          <Setting label="Who" options={['Everyone', 'Those involved']} />
          {flow.built ? null : <p className="s2-note">Hybrid matches both the video and the pitch, and suits most clips. The 3D opens when everyone is done.</p>}
        </Section>
      );
      if (!flow.built) return how;
      return (
        <>
          <Who {...props}>
            <Facts rows={[['Typically off by', `${c.px.toFixed(1)} px`], ['Outline overlap', `${c.silhouette}%`]]} />
          </Who>
          <Section title="Off the video by">
            <ul className="s2-parts s2-parts--bars">
              {c.regions.map((r) => <li key={r.name}><span>{r.name}</span><i><b style={{ width: `${(r.px / most) * 100}%` }} /></i><span>{r.px.toFixed(1)} px</span></li>)}
            </ul>
          </Section>
          {how}
        </>
      );
    }
    default:
      return <Offside {...props} />;
  }
}
