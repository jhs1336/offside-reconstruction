import { useState, type PointerEvent, type ReactNode } from 'react';
import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import {
  attackers, DISCLAIMER, distance, frames, frameTime, sideOf, signed, steps, useMock, VERDICT_TEXT, VIEWS, type StepId,
} from '../_shared/data';
import './style.css';

const LIGHT: SceneTheme = {
  sky: '#eceef1', ground: '#d3d7db', line: '#ffffff', blue: '#3a62e0', gold: '#e0a02e', keeper: '#6d757e',
  plane: '#e8590c', shadows: true,
};
const DARK: SceneTheme = { ...LIGHT, sky: '#1b1e22', ground: '#363b41', line: '#8d959e', blue: '#5b82ff', gold: '#f0b548', keeper: '#a5adb6', plane: '#ff7a2f' };
const FOOTAGE = { plane: '#ff7a2f', blue: '#86a2ff', gold: '#f4c878', keeper: '#e3e8ec', pitch: '#ff9a5f' };
const ICONS: Readonly<Record<StepId, ReactNode>> = {
  moment: <><circle cx="12" cy="12" r="8.5" /><path d="M12 7v5l3.5 2" /></>,
  pitch: <><path d="M3 5.5h18v13H3zM12 5.5v13" /><circle cx="12" cy="12" r="2.6" /></>,
  players: <><circle cx="12" cy="6" r="2.6" /><path d="M7 20v-5a5 5 0 0 1 10 0v5" /></>,
  teams: <path d="m8 4-5 3 2 4 2-1v10h10V10l2 1 2-4-5-3a4 4 0 0 1-8 0Z" />,
  bodies: <path d="m12 3 8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" />,
  offside: <path d="M6 21V3M6 4h13v9H6M12.500 4v9M6 8.500h13" />,
};

function CanvasTool() {
  const m = useMock('behind');
  const [dark, setDark] = useState(false);
  const [open, setOpen] = useState(true);
  const [at, setAt] = useState({ x: 0, y: 0 });
  const a = m.attacker;
  const drag = (e: PointerEvent<HTMLElement>) => {
    if ((e.target as Element).closest('button')) return;
    const from = { x: e.clientX - at.x, y: e.clientY - at.y };
    const bar = e.currentTarget;
    bar.setPointerCapture(e.pointerId);
    bar.onpointermove = (p) => setAt({ x: p.clientX - from.x, y: p.clientY - from.y });
    bar.onpointerup = () => {
      bar.onpointermove = null;
    };
  };
  return (
    <div className="cv" data-dark={dark || undefined}>
      <div className="cv-stage">
        <Scene3D offside={m.step === 'offside'} theme={dark ? DARK : LIGHT} view={m.view} selected={m.selected} onSelect={m.setSelected} shift={SHIFT} />
      </div>

      <header className="cv-island cv-file">
        <strong>Pass at 0:30</strong>
        <button type="button" onClick={() => setDark(!dark)}>{dark ? 'Light' : 'Dark'}</button>
        <button type="button" data-later>Export</button>
      </header>

      <nav className="cv-island cv-rail" aria-label="Steps">
        {steps.map((s) => (
          <button key={s.id} type="button" aria-current={m.step === s.id ? 'step' : undefined} onClick={() => m.setStep(s.id)}>
            <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">{ICONS[s.id]}</svg>
            {s.name}
          </button>
        ))}
      </nav>

      <aside className="cv-island cv-side" aria-label="Details">
        {m.step === 'offside' ? (
          <>
            <h1>{distance(a.cm)} {sideOf(a.cm)}</h1>
            <p><b>{VERDICT_TEXT[a.verdict]}</b>, give or take {a.rangeCm} cm</p>
            <ul>
              {attackers.map((x) => (
                <li key={x.key}><button type="button" aria-pressed={x.key === m.selected} onClick={() => m.setSelected(x.key)}><span>{x.name}</span><span>{signed(x.cm)}</span></button></li>
              ))}
            </ul>
            <details>
              <summary>Body parts</summary>
              <dl>{a.parts.slice(0, 6).map((p) => <div key={p.name}><dt>{p.name}</dt><dd>{signed(p.cm)}</dd></div>)}</dl>
            </details>
            <details>
              <summary>Where the uncertainty comes from</summary>
              <dl>{a.sources.filter((s) => s.cm > 0).map((s) => <div key={s.name}><dt>{s.name}</dt><dd>±{s.cm} cm</dd></div>)}</dl>
            </details>
            <p className="cv-note">{DISCLAIMER}</p>
          </>
        ) : (
          <>
            <h1>{m.current.name}</h1>
            <p>{m.current.summary}</p>
            <dl>{m.current.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
            <button type="button" className="cv-action" data-later>{m.current.action}</button>
          </>
        )}
      </aside>

      {open ? (
        <section className="cv-island cv-footage" aria-label="Footage" style={{ transform: `translate(${at.x}px, ${at.y}px)` }}>
          <header onPointerDown={drag}>
            <strong>Footage</strong>
            <button type="button" aria-label="Previous frame" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>‹</button>
            <span>{frameTime(m.frame)}</span>
            <button type="button" aria-label="Next frame" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>›</button>
            <button type="button" onClick={() => setOpen(false)}>Hide</button>
          </header>
          <div><Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={m.setSelected} colours={FOOTAGE} /></div>
        </section>
      ) : null}

      <div className="cv-island cv-views" role="group" aria-label="3D view">
        {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === m.view} onClick={() => m.setView(v.id)}>{v.name}</button>)}
        {open ? null : <button type="button" onClick={() => setOpen(true)}>Show footage</button>}
      </div>
    </div>
  );
}
const SHIFT = [0.03, 0.03] as const;
mount(<CanvasTool />);
