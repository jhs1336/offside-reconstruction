import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import {
  attackers, DISCLAIMER, distance, frames, frameTime, sideOf, signed, steps, useMock, VERDICT_TEXT, VIEWS,
} from '../_shared/data';
import { Elevation } from './Elevation';
import './style.css';

const THEME: SceneTheme = {
  sky: '#ffffff', ground: '#ffffff', line: '#7f97a8', blue: '#9db9e6', gold: '#ecc877', keeper: '#c3cdd4',
  plane: '#d1341f', planeOpacity: 0.14, ink: '#16324a',
};
const FOOTAGE = { plane: '#ff4a33', blue: '#a9c6f7', gold: '#ffd984', keeper: '#dfe7ec', pitch: '#ff4a33' };

function Survey() {
  const m = useMock('behind');
  const a = m.attacker;
  return (
    <div className="sv">
      <header className="sv-head">
        <h1>{a.name}, {distance(a.cm)} {sideOf(a.cm)}</h1>
        <p>{VERDICT_TEXT[a.verdict]}. Tolerance ±{a.rangeCm} cm, measured at the {a.part}.</p>
        <button type="button" data-later>Print sheet</button>
        <button type="button" data-later>Save</button>
      </header>

      <section className="sv-top" aria-label="Side elevation">
        <Elevation a={a} onSelect={m.setSelected} />
      </section>

      <section className="sv-plate" aria-label="Footage">
        <header>
          <h2>Footage</h2>
          <div>
            <button type="button" aria-label="Previous frame" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>−</button>
            <span>{frameTime(m.frame)}</span>
            <button type="button" aria-label="Next frame" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>+</button>
          </div>
        </header>
        <div className="sv-picture"><Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={m.setSelected} colours={FOOTAGE} fit="slice" crop={[130, 0, 800, 720]} /></div>
      </section>

      <section className="sv-plate" aria-label="3D drawing">
        <header>
          <h2>Drawing</h2>
          <div role="group" aria-label="3D view">
            {VIEWS.filter((v) => v.id !== 'side').map((v) => <button key={v.id} type="button" aria-pressed={v.id === m.view} onClick={() => m.setView(v.id)}>{v.name}</button>)}
          </div>
        </header>
        <div className="sv-picture"><Scene3D offside={m.step === 'offside'} theme={THEME} view={m.view} selected={m.selected} onSelect={m.setSelected} /></div>
      </section>

      <section className="sv-schedule" aria-label="Schedule">
        {m.step === 'offside' ? (
          <>
            <table>
              <thead><tr><th>Attacker</th><th>To the line</th><th>Tolerance</th></tr></thead>
              <tbody>
                {attackers.map((x) => (
                  <tr key={x.key} data-selected={x.key === m.selected || undefined}>
                    <th scope="row"><button type="button" onClick={() => m.setSelected(x.key)}>{x.name}</button></th>
                    <td>{signed(x.cm)}</td>
                    <td>±{x.rangeCm} cm</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <table>
              <thead><tr><th>Tolerance from</th><th>Share</th></tr></thead>
              <tbody>
                {a.sources.filter((s) => s.cm > 0).map((s) => <tr key={s.name}><th scope="row">{s.name}</th><td>±{s.cm} cm</td></tr>)}
              </tbody>
            </table>
            <p>{DISCLAIMER}</p>
          </>
        ) : (
          <>
            <h2>{m.current.question}</h2>
            <table><tbody>{m.current.facts.map(([k, v]) => <tr key={k}><th scope="row">{k}</th><td>{v}</td></tr>)}</tbody></table>
            <button type="button" data-later>{m.current.action}</button>
          </>
        )}
      </section>

      <nav className="sv-sheets" aria-label="Steps">
        {steps.map((s, i) => (
          <button key={s.id} type="button" aria-current={m.step === s.id ? 'step' : undefined} onClick={() => m.setStep(s.id)}>
            {i + 1} {s.name}
          </button>
        ))}
        <span>leicester_60s.mkv, frame 757, pitch 105 × 70 m</span>
      </nav>
    </div>
  );
}
mount(<Survey />);
