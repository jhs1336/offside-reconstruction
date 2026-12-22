import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import {
  attackers, CHOSEN_FRAME, DISCLAIMER, distance, frames, frameTime, LINE_TEXT, sideOf, signed, steps, useMock,
  VERDICT_TEXT, VIEWS,
} from '../_shared/data';
import './style.css';

const THEME: SceneTheme = {
  sky: '#dfe9ee', ground: '#6fa865', mown: '#77b06c', line: '#ffffff', blue: '#2f55c8', gold: '#c8963e',
  keeper: '#3c4048', plane: '#e5484d', shadows: true,
};
const FOOTAGE = { plane: '#ff5a5f', blue: '#6f93ff', gold: '#f0c274', keeper: '#d0d3d8', pitch: '#41e08a' };

function Workspace() {
  const m = useMock('camera');
  const a = m.attacker;
  const total = Math.max(...a.sources.map((s) => s.cm));
  return (
    <div className="ws">
      <aside className="ws-side">
        <p className="ws-brand">Offside</p>
        <nav aria-label="Steps">
          {steps.map((s) => (
            <button key={s.id} type="button" aria-current={m.step === s.id ? 'step' : undefined} onClick={() => m.setStep(s.id)}>
              <svg width="18" height="18" viewBox="0 0 18 18" aria-label="Done"><circle cx="9" cy="9" r="9" /><path d="m5 9.2 2.7 2.7L13 6.5" /></svg>
              <span>{s.name}<small>{s.summary}</small></span>
            </button>
          ))}
        </nav>
        <button type="button" className="ws-quiet" data-later>All incidents</button>
      </aside>

      <main className="ws-main">
        <header className="ws-head">
          <div>
            <h1>Pass at 0:30</h1>
            <p>leicester_60s.mkv, frame {CHOSEN_FRAME}. Saved just now.</p>
          </div>
          <button type="button" className="ws-button" data-later>Share</button>
          <button type="button" className="ws-button ws-button--main" data-later>Export report</button>
        </header>

        {m.step === 'offside' ? (
          <section className="ws-card ws-result" aria-label="Result">
            <div>
              <p className="ws-badge" data-verdict={a.verdict}>{VERDICT_TEXT[a.verdict]}</p>
              <h2>{a.name} is {distance(a.cm)} {sideOf(a.cm)}</h2>
              <p>Measured at the {a.part}. Line {LINE_TEXT}. {DISCLAIMER}</p>
            </div>
            <dl>
              <div><dt>Uncertainty</dt><dd>±{a.rangeCm} cm</dd></div>
              <div><dt>Chance of being beyond</dt><dd>{a.chance}</dd></div>
            </dl>
          </section>
        ) : (
          <section className="ws-card ws-result" aria-label={m.current.name}>
            <div>
              <h2>{m.current.question}</h2>
              <p>{m.current.summary}.</p>
              <button type="button" className="ws-button" data-later>{m.current.action}</button>
            </div>
            <dl>{m.current.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
          </section>
        )}

        <div className="ws-views">
          <section className="ws-card">
            <header><h3>Footage</h3>
              <div className="ws-stepper">
                <button type="button" aria-label="Previous frame" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>‹</button>
                <span>{frameTime(m.frame)}</span>
                <button type="button" aria-label="Next frame" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>›</button>
              </div>
            </header>
            <div className="ws-view"><Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={m.setSelected} colours={FOOTAGE} /></div>
          </section>
          <section className="ws-card">
            <header><h3>3D</h3>
              <div className="ws-tabs" role="group" aria-label="3D view">
                {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === m.view} onClick={() => m.setView(v.id)}>{v.name}</button>)}
              </div>
            </header>
            <div className="ws-view"><Scene3D offside={m.step === 'offside'} theme={THEME} view={m.view} selected={m.selected} onSelect={m.setSelected} /></div>
          </section>
        </div>

        <div className="ws-details">
          <section className="ws-card">
            <header><h3>Attackers</h3></header>
            <table>
              <thead><tr><th>Player</th><th>Position</th><th>To the line</th><th>Uncertainty</th></tr></thead>
              <tbody>
                {attackers.map((x) => (
                  <tr key={x.key} data-selected={x.key === m.selected || undefined}>
                    <td><button type="button" onClick={() => m.setSelected(x.key)}>{x.name}</button></td>
                    <td><span className="ws-badge" data-verdict={x.verdict}>{VERDICT_TEXT[x.verdict]}</span></td>
                    <td>{signed(x.cm)}</td>
                    <td>±{x.rangeCm} cm</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          <section className="ws-card">
            <header><h3>Where the uncertainty comes from</h3></header>
            <ul className="ws-bars">
              {a.sources.filter((s) => s.cm > 0).map((s) => (
                <li key={s.name}><span>{s.name}</span><i><b style={{ width: `${(s.cm / total) * 100}%` }} /></i><span>±{s.cm} cm</span></li>
              ))}
            </ul>
          </section>
        </div>
      </main>
    </div>
  );
}
mount(<Workspace />);
