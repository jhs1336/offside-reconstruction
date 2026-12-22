import { useState } from 'react';
import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import { attackers, DISCLAIMER, distance, frames, frameTime, sideOf, steps, useMock, VERDICT_TEXT, VIEWS } from '../_shared/data';
import './style.css';

const THEME: SceneTheme = {
  sky: '#c9dbe2', ground: '#5f9a63', line: '#ffffff', blue: '#3157c9', gold: '#d09a3c', keeper: '#2e3a40',
  plane: '#ff6b4a', shadows: true,
};
const FOOTAGE = { plane: '#ff7a5c', blue: '#7f9fff', gold: '#f4c878', keeper: '#e3e8ea', pitch: '#5fe3d2' };

function Guided() {
  const m = useMock('behind');
  const [rebuilt, setRebuilt] = useState(true);
  const a = m.attacker;
  const at = steps.findIndex((s) => s.id === m.step);
  const last = at === steps.length - 1;
  const has3d = m.step === 'bodies' || m.step === 'offside';
  const in3d = has3d && rebuilt;
  return (
    <div className="gd">
      <header className="gd-top">
        <button type="button" data-later>Close</button>
        <ol aria-label="Steps">
          {steps.map((s, i) => (
            <li key={s.id}>
              <button type="button" aria-current={i === at ? 'step' : undefined} data-done={i <= at || undefined} onClick={() => m.setStep(s.id)}>{s.name}</button>
            </li>
          ))}
        </ol>
        <button type="button" data-later>Save</button>
      </header>

      <main className="gd-main">
        <div className="gd-stage" data-video={!in3d || undefined}>
          {in3d ? (
            <Scene3D offside={m.step === 'offside'} theme={THEME} view={m.view} selected={m.selected} onSelect={m.setSelected} />
          ) : (
            <Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={m.setSelected} colours={FOOTAGE} />
          )}
          <div className="gd-tools">
            {has3d ? (
              <div role="group" aria-label="Picture">
                <button type="button" aria-pressed={!rebuilt} onClick={() => setRebuilt(false)}>Video</button>
                <button type="button" aria-pressed={rebuilt} onClick={() => setRebuilt(true)}>3D</button>
              </div>
            ) : null}
            {in3d ? (
              <div role="group" aria-label="3D view">
                {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === m.view} onClick={() => m.setView(v.id)}>{v.name}</button>)}
              </div>
            ) : null}
            {m.step === 'moment' ? (
              <div role="group" aria-label="Frames">
                <button type="button" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>Earlier</button>
                <output>{frameTime(m.frame)}</output>
                <button type="button" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>Later</button>
              </div>
            ) : null}
          </div>
        </div>

        <section className="gd-ask">
          <h1>{m.current.question}</h1>
          {last ? (
            <>
              <ul className="gd-people">
                {attackers.map((x) => (
                  <li key={x.key}>
                    <button type="button" aria-pressed={x.key === m.selected} data-verdict={x.verdict} onClick={() => m.setSelected(x.key)}>
                      <strong>{x.name}</strong>
                      <span>{VERDICT_TEXT[x.verdict]}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="gd-answer">
                {a.name}’s {a.part} was about <strong>{distance(a.cm)}</strong> {sideOf(a.cm)}. The true distance is
                probably within {a.rangeCm} cm of that, so{' '}
                {a.verdict === 'unclear' ? 'this one is too close to tell' : 'the answer holds either way'}.
              </p>
              <p className="gd-note">{DISCLAIMER}</p>
            </>
          ) : (
            <dl>{m.current.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
          )}
          <div className="gd-actions">
            <button type="button" className="gd-next" data-later={last || undefined} onClick={() => (last ? undefined : m.setStep(steps[at + 1].id))}>
              {last ? 'Save the result' : 'Looks right'}
            </button>
            <button type="button" data-later>{m.current.action}</button>
          </div>
        </section>
      </main>
    </div>
  );
}
mount(<Guided />);
