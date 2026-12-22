/**
 * The result as live TV graphics. The Matchday mockup is this screen with its
 * steps; the newer mockups open it over the app, without them, to show a result.
 */
import { useEffect, useState } from 'react';
import { Footage } from '../Footage';
import { Scene3D, type SceneTheme } from '../Scene3D';
import {
  attackerByKey, attackers, DISCLAIMER, distance, frames, frameTime, sideOf, steps, useMock, VERDICT_TEXT, VIEWS, type Attacker,
} from '../data';
import './matchday.css';

const THEME: SceneTheme = {
  sky: '#0b2136', ground: '#2b6b45', mown: '#317750', line: '#f2fbff', blue: '#3a62ea', gold: '#eab04a',
  keeper: '#aab6c2', plane: '#ff3d8b', planeOpacity: 0.32, shadows: true,
};
/** The whole plane covers far more of the picture, so it is drawn lighter. */
const WHOLE: SceneTheme = { ...THEME, planeOpacity: 0.17 };
const FOOTAGE = { plane: '#ff3d8b', blue: '#7d9bff', gold: '#ffcf70', keeper: '#dfe7ee', pitch: '#ff3d8b' };

/** The margin on a scale: the line at zero, the estimate, and how far off it could be. */
function Scale({ a }: { readonly a: Attacker }) {
  const low = a.cm - a.rangeCm;
  const high = a.cm + a.rangeCm;
  const pad = Math.max(40, (Math.max(high, 0) - Math.min(low, 0)) * 0.12);
  const from = Math.min(low, 0) - pad;
  const span = Math.max(high, 0) + pad - from;
  const at = (cm: number) => `${((cm - from) / span) * 100}%`;
  return (
    <div className="md-scale" role="img" aria-label={`Between ${low} and ${high} cm from the line`}>
      <i className="md-scale__range" style={{ left: at(low), right: `calc(100% - ${at(high)})` }} />
      <i className="md-scale__mark" style={{ left: at(a.cm) }} />
      <i className="md-scale__line" style={{ left: at(0) }} />
      <span style={{ left: at(0) }}>Line</span>
      <span style={{ left: at(a.cm) }}>±{a.rangeCm} cm</span>
    </div>
  );
}

export function Matchday({ attacker, onClose, wholePlane = false, nameOf = (key) => attackerByKey(key).name }: {
  /** Who to show first. */
  readonly attacker?: string;
  /** Given: only the result, with a way back to the app. */
  readonly onClose?: () => void;
  readonly wholePlane?: boolean;
  readonly nameOf?: (key: string) => string;
}) {
  const m = useMock('behind', attacker);
  useEffect(() => {
    if (!onClose) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [onClose]);
  const [swapped, setSwapped] = useState(false);
  const a = m.attacker;
  const footage = (
    <Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={swapped ? m.setSelected : undefined} colours={FOOTAGE} wholePlane={wholePlane} nameOf={nameOf} fit="slice" names={swapped} crop={swapped ? undefined : [330, 150, 780, 439]} />
  );
  const rebuilt = (
    <Scene3D offside={m.step === 'offside'} theme={wholePlane ? WHOLE : THEME} view={m.view} selected={m.selected} onSelect={swapped ? undefined : m.setSelected} shift={swapped ? undefined : SHIFT} showDistance={!swapped} wholePlane={wholePlane} />
  );
  return (
    <div className="md" data-result={onClose ? true : undefined}>
      <div className="md-stage" key={swapped ? 'footage' : 'scene'}>{swapped ? footage : rebuilt}</div>

      <header className="md-bug">
        <b className="md-gold">Gold</b>
        <b className="md-blue">Blue</b>
        <span>{frameTime(m.frame)}</span>
        <div>
          <button type="button" aria-label="Previous frame" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>‹</button>
          <button type="button" aria-label="Next frame" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>›</button>
        </div>
      </header>

      <aside className="md-corner">
        <div className="md-inset">
          {swapped ? rebuilt : footage}
          <button type="button" className="md-swap" onClick={() => setSwapped(!swapped)}>
            <span>{swapped ? 'Make the 3D large' : 'Make the footage large'}</span>
          </button>
        </div>
        <div className="md-views" role="group" aria-label="3D view">
          {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === m.view} onClick={() => m.setView(v.id)}>{v.name}</button>)}
        </div>
      </aside>

      {m.step === 'offside' ? (
        <section className="md-caption" aria-label="Result">
          <div className="md-tabs" role="group" aria-label="Attacker">
            {attackers.map((x) => <button key={x.key} type="button" aria-pressed={x.key === m.selected} onClick={() => m.setSelected(x.key)}>{nameOf(x.key)}</button>)}
          </div>
          <div className="md-plate" key={a.key}>
            <div className="md-who" data-verdict={a.verdict}>
              <h1>{VERDICT_TEXT[a.verdict]}</h1>
              <p>{nameOf(a.key)}, measured at the {a.part}</p>
            </div>
            <p className="md-number">{distance(a.cm)}<small>{sideOf(a.cm)}</small></p>
            <Scale a={a} />
          </div>
          <p className="md-small">{DISCLAIMER}</p>
        </section>
      ) : (
        <section className="md-caption" aria-label={m.current.name}>
          <div className="md-plate" key={m.step}>
            <div className="md-who"><h1>{m.current.name}</h1><p>{m.current.summary}</p></div>
            <dl>{m.current.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
            <button type="button" data-later>{m.current.action}</button>
          </div>
        </section>
      )}

      <footer className="md-order">
        {onClose ? <button type="button" className="md-back" onClick={onClose}>Back to the app (Esc)</button> : null}
        <nav aria-label="Steps" hidden={onClose !== undefined}>
          {steps.map((s) => (
            <button key={s.id} type="button" aria-current={m.step === s.id ? 'step' : undefined} onClick={() => m.setStep(s.id)}>
              {s.name}<small>{s.summary}</small>
            </button>
          ))}
        </nav>
        <button type="button" className="md-save" data-later>{onClose ? 'Save picture' : 'Save'}</button>
      </footer>
    </div>
  );
}
/** The caption covers the bottom, so the scene sits a little higher. */
const SHIFT = [0.04, 0.09] as const;
