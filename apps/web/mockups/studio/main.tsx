import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import {
  attackers, CHOSEN_FRAME, DISCLAIMER, distance, frames, frameTime, LINE_TEXT, people, sideOf, signed, steps,
  useMock, VERDICT_TEXT, VIEWS, type Kit,
} from '../_shared/data';
import './style.css';

const THEME: SceneTheme = {
  sky: '#17181a', ground: '#3d5c3a', mown: '#426340', line: '#e8ebe6', blue: '#3f66d9', gold: '#d3a75a',
  keeper: '#9a9da3', plane: '#ffb224', shadows: true,
};
const FOOTAGE = { plane: '#ffb224', blue: '#6f93ff', gold: '#f0c274', keeper: '#d0d3d8', pitch: '#4c9dff' };
const GROUPS: readonly (readonly [string, readonly Kit[]])[] = [
  ['Attacking', ['gold']],
  ['Defending', ['keeper', 'blue']],
];

function Studio() {
  const m = useMock('behind');
  const a = m.attacker;
  const reach = Math.max(...a.parts.map((p) => Math.abs(p.cm)));
  return (
    <div className="st">
      <header className="st-top">
        <strong>leicester_60s</strong>
        <nav aria-label="Steps">
          {steps.map((s) => (
            <button key={s.id} type="button" aria-current={m.step === s.id ? 'step' : undefined} onClick={() => m.setStep(s.id)}>
              {s.name}
            </button>
          ))}
        </nav>
        <span className="st-saved">All changes saved</span>
        <button type="button" className="st-primary" data-later>Export</button>
      </header>

      <aside className="st-left" aria-label="People">
        {GROUPS.map(([name, kits]) => (
          <section key={name}>
            <h2>{name}</h2>
            <ul>
              {people.filter((p) => kits.includes(p.kit)).map((p) => {
                const measured = attackers.some((x) => x.key === p.key);
                return (
                  <li key={p.key}>
                    <button type="button" aria-pressed={p.key === m.selected} disabled={!measured} onClick={() => m.setSelected(p.key)}>
                      <i style={{ background: THEME[p.kit] }} />
                      <span>{p.name}</span>
                      <small>{p.role}</small>
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
      </aside>

      <main className="st-viewers">
        <figure>
          <figcaption>
            Footage <span>{m.current.name}</span>
          </figcaption>
          <div className="st-view">
            <Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={m.setSelected} colours={FOOTAGE} />
          </div>
        </figure>
        <figure>
          <figcaption>
            3D
            <select aria-label="3D view" value={m.view} onChange={(e) => m.setView(e.target.value as typeof m.view)}>
              {VIEWS.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
            </select>
          </figcaption>
          <div className="st-view">
            <Scene3D offside={m.step === 'offside'} theme={THEME} view={m.view} selected={m.selected} onSelect={m.setSelected} />
          </div>
        </figure>
      </main>

      <aside className="st-right" aria-label="Inspector">
        {m.step === 'offside' ? (
          <>
            <section>
              <h2>{a.name}</h2>
              <p className="st-verdict" data-verdict={a.verdict}>{VERDICT_TEXT[a.verdict]}</p>
              <dl className="st-facts">
                <div><dt>Margin</dt><dd>{distance(a.cm)} {sideOf(a.cm)}</dd></div>
                <div><dt>Uncertainty</dt><dd>±{a.rangeCm} cm</dd></div>
                <div><dt>Chance of being beyond</dt><dd>{a.chance}</dd></div>
                <div><dt>Measured at</dt><dd>{a.part}</dd></div>
              </dl>
            </section>
            <section>
              <h2>Body parts</h2>
              <ul className="st-bars">
                {a.parts.slice(0, 7).map((p) => (
                  <li key={p.name}>
                    <span>{p.name}</span>
                    <i><b style={{ width: `${(Math.abs(p.cm) / reach) * 100}%` }} /></i>
                    <span>{signed(p.cm)}</span>
                  </li>
                ))}
              </ul>
            </section>
            <section>
              <h2>Uncertainty from</h2>
              <dl className="st-facts">
                {a.sources.filter((s) => s.cm > 0).map((s) => <div key={s.name}><dt>{s.name}</dt><dd>±{s.cm} cm</dd></div>)}
              </dl>
            </section>
            <p className="st-note">Line {LINE_TEXT}. {DISCLAIMER}</p>
          </>
        ) : (
          <section>
            <h2>{m.current.name}</h2>
            <dl className="st-facts">
              {m.current.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
            </dl>
            <button type="button" className="st-secondary" data-later>{m.current.action}</button>
          </section>
        )}
      </aside>

      <footer className="st-time" aria-label="Frames">
        <div className="st-transport">
          <button type="button" aria-label="Previous frame" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>‹</button>
          <button type="button" aria-label="Next frame" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>›</button>
          <output>{frameTime(m.frame)}</output>
          <span>Frame {m.frame}</span>
          {m.frame !== CHOSEN_FRAME ? <button type="button" onClick={() => m.setFrame(CHOSEN_FRAME)}>Back to the pass</button> : null}
        </div>
        <ol>
          {frames.map((f) => (
            <li key={f.n}>
              <button type="button" aria-label={`Frame ${f.n}`} aria-pressed={f.n === m.frame} data-chosen={f.n === CHOSEN_FRAME || undefined} onClick={() => m.setFrame(f.n)}>
                <img src={f.url} alt="" />
              </button>
            </li>
          ))}
        </ol>
      </footer>
    </div>
  );
}
mount(<Studio />);
