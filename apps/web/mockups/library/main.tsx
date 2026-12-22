import { useState } from 'react';
import { Footage } from '../_shared/Footage';
import { Scene3D, type SceneTheme } from '../_shared/Scene3D';
import { mount } from '../_shared/mount';
import {
  attackers, DISCLAIMER, distance, frames, frameTime, sideOf, signed, steps, useMock, VERDICT_TEXT, VIEWS,
} from '../_shared/data';
import './style.css';

const THEME: SceneTheme = {
  sky: '#d5dde4', ground: '#5d8a62', mown: '#639269', line: '#ffffff', blue: '#345bd0', gold: '#d6a144',
  keeper: '#2c343d', plane: '#e2543a', shadows: true,
};
const FOOTAGE = { plane: '#ff6b4d', blue: '#86a2ff', gold: '#f4c878', keeper: '#e3e8ec', pitch: '#ffd257' };
const THUMBS = import.meta.glob<string>('./media/*.jpg', { eager: true, query: '?url', import: 'default' });
/** Real saved incidents: id, video, frame, people found, bodies rebuilt. */
const INCIDENTS = [
  ['9af1', 'Leicester v Arsenal', 757, 11, 11],
  ['39bc', 'Leicester v Arsenal', 734, 10, 10],
  ['c9f6', 'Leicester v Arsenal', 724, 10, 10],
  ['4034', 'Leicester v Arsenal', 130, 8, 8],
  ['6548', 'Chelsea v Burnley', 53, 15, 15],
  ['daae', 'Leicester v Arsenal', 1647, 13, 0],
  ['da30', 'Leicester v Arsenal', 1292, 8, 0],
  ['dea0', 'Leicester v Arsenal', 812, 13, 0],
] as const;
type Layout = 'both' | 'footage' | '3d';

function Library() {
  const m = useMock('behind');
  const [layout, setLayout] = useState<Layout>('both');
  const [find, setFind] = useState('');
  const a = m.attacker;
  const shown = INCIDENTS.filter(([, name, n]) => `${name} ${frameTime(n)}`.toLowerCase().includes(find.toLowerCase()));
  return (
    <div className="lb">
      <aside className="lb-list" aria-label="Incidents">
        <header>
          <h2>Incidents</h2>
          <button type="button" data-later>Import video</button>
        </header>
        <input type="search" placeholder="Find a match or time" aria-label="Find an incident" value={find} onChange={(e) => setFind(e.target.value)} />
        <ul>
          {shown.map(([id, name, n, found, bodies]) => (
            <li key={id}>
              <button type="button" aria-current={id === '9af1' || undefined} data-later={id === '9af1' ? undefined : true}>
                <img src={THUMBS[`./media/${id}.jpg`]} alt="" />
                <span>
                  <strong>{name}</strong>
                  <span>{frameTime(n)}, {found} people</span>
                  <small data-ready={bodies > 0 || undefined}>{id === '9af1' ? 'Finished' : bodies > 0 ? 'Bodies ready' : 'Needs bodies'}</small>
                </span>
              </button>
            </li>
          ))}
          {shown.length === 0 ? <li className="lb-none">No incident matches “{find}”.</li> : null}
        </ul>
      </aside>

      <main className="lb-main">
        <header className="lb-head">
          <h1>Leicester v Arsenal, 0:30</h1>
          <button type="button" data-later>Export</button>
          <button type="button" data-later>Delete</button>
        </header>
        <nav className="lb-steps" aria-label="Steps">
          {steps.map((s) => <button key={s.id} type="button" aria-current={m.step === s.id ? 'step' : undefined} onClick={() => m.setStep(s.id)}>{s.name}</button>)}
          <span role="group" aria-label="Pictures">
            {(['footage', 'both', '3d'] as const).map((l) => (
              <button key={l} type="button" aria-pressed={layout === l} onClick={() => setLayout(l)}>{l === '3d' ? '3D' : l === 'both' ? 'Both' : 'Footage'}</button>
            ))}
          </span>
        </nav>

        <div className="lb-pictures" data-layout={layout}>
          {layout !== '3d' ? (
            <section aria-label="Footage">
              <Footage step={m.step} frame={m.frame} selected={m.selected} onSelect={m.setSelected} colours={FOOTAGE} />
              <div className="lb-tools">
                <button type="button" aria-label="Previous frame" disabled={m.frame === frames[0].n} onClick={() => m.setFrame(m.frame - 1)}>‹</button>
                <span>{frameTime(m.frame)}</span>
                <button type="button" aria-label="Next frame" disabled={m.frame === frames.at(-1)!.n} onClick={() => m.setFrame(m.frame + 1)}>›</button>
              </div>
            </section>
          ) : null}
          {layout !== 'footage' ? (
            <section aria-label="3D">
              <Scene3D offside={m.step === 'offside'} theme={THEME} view={m.view} selected={m.selected} onSelect={m.setSelected} />
              <div className="lb-tools">
                <select aria-label="3D view" value={m.view} onChange={(e) => m.setView(e.target.value as typeof m.view)}>
                  {VIEWS.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
                </select>
              </div>
            </section>
          ) : null}
        </div>

        {m.step === 'offside' ? (
          <div className="lb-info">
            <section>
              <h2>{VERDICT_TEXT[a.verdict]}</h2>
              <p className="lb-big">{a.name} is {distance(a.cm)} {sideOf(a.cm)}, give or take {a.rangeCm} cm.</p>
              <p>Measured at the {a.part}. {DISCLAIMER}</p>
            </section>
            <section>
              <h2>Attackers</h2>
              <ul>
                {attackers.map((x) => (
                  <li key={x.key}>
                    <button type="button" aria-pressed={x.key === m.selected} onClick={() => m.setSelected(x.key)}>
                      <span>{x.name}</span><span>{signed(x.cm)}</span><span>±{x.rangeCm} cm</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
            <section>
              <h2>Uncertainty from</h2>
              <dl>{a.sources.filter((s) => s.cm > 0).map((s) => <div key={s.name}><dt>{s.name}</dt><dd>±{s.cm} cm</dd></div>)}</dl>
            </section>
          </div>
        ) : (
          <div className="lb-info">
            <section><h2>{m.current.question}</h2><p>{m.current.summary}.</p><button type="button" className="lb-action" data-later>{m.current.action}</button></section>
            <section><h2>Details</h2><dl>{m.current.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></section>
          </div>
        )}
      </main>
    </div>
  );
}
mount(<Library />);
