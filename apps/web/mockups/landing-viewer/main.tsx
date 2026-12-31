/** A landing page whose top half is the app's own 3D viewer, open on a real call. */
import { useState } from 'react';
import '@fontsource-variable/archivo/standard.css';
import { distance, plusMinus, sideOf, signed, VERDICT } from '../../src/app/format';
import { badgeOf, paintOf, type Teams } from '../../src/app/people';
import { VIEWS, type View } from '../../src/app/incident/views';
import { appShot, useCall, useKits, type Call, type CallId } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS, WEBSITE } from '../_shared/landing/facts';
import { Frame } from '../_shared/landing/Frame';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { Range } from '../_shared/landing/parts';
import { Viewer } from '../_shared/landing/Viewer';
import { mount } from '../_shared/mount';
import './style.css';

const CALLS: readonly { readonly id: CallId; readonly name: string }[] = [
  { id: 'beyond', name: 'Beyond the line' },
  { id: 'behind', name: 'Behind the line' },
  { id: 'close', name: 'Too close' },
];

const Buttons = ({ large = false }: { readonly large?: boolean }) => (
  <div className="buttons" data-large={large || undefined}>
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

function Panel({ call, teams, picked, onPick }: { readonly call: Call; readonly teams: Teams; readonly picked: string; readonly onPick: (key: string) => void }) {
  const a = call.attackers.find((m) => m.key === picked) ?? call.attackers[0];
  const who = (key: string) => call.scene.selection.people.find((p) => p.key === key)!;
  return (
    <aside className="panel">
      <div aria-live="polite">
        <p className="panel__verdict" data-verdict={a.classification}>{VERDICT[a.classification]}</p>
        <p className="panel__margin"><strong>{distance(a.margin_m)}</strong> {sideOf(a.margin_m)}</p>
        <Range m={a.margin_m} range={a.uncertainty.range_m} />
        <dl>
          <div><dt>Could be off by</dt><dd>{plusMinus(a.uncertainty.range_m)}</dd></div>
          <div><dt>Decided by</dt><dd>{a.leading.point.part}</dd></div>
        </dl>
      </div>
      <h3>Attackers</h3>
      <ul>
        {call.attackers.slice(0, 4).map((m) => {
          const { fill, ink } = paintOf(who(m.key), teams);
          return (
            <li key={m.key}>
              <button type="button" aria-pressed={m.key === a.key} onClick={() => onPick(m.key)}>
                <b style={{ background: fill, color: ink }}>{badgeOf(who(m.key))}</b>
                Player {badgeOf(who(m.key))}
                <span>{signed(m.margin_m)}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}

function Demo() {
  const [id, setId] = useState<CallId>('beyond');
  const call = useCall(id);
  const teams = useKits(call);
  const [view, setView] = useState<View>('behind');
  const [turn, setTurn] = useState(0);
  const [shown, setShown] = useState<'3d' | 'footage'>('3d');
  const [picked, setPicked] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const attacker = call?.attackers.find((m) => m.key === picked)?.key ?? call?.attackers[0].key ?? null;
  const pick = (key: string) => { if (call?.attackers.some((m) => m.key === key)) setPicked(key); };
  return (
    <section className="demo" aria-label="Try the 3D viewer">
      <header className="demo__bar">
        <div className="segments" role="group" aria-label="Call">
          {CALLS.map((c) => <button key={c.id} type="button" aria-pressed={c.id === id} onClick={() => { setId(c.id); setPicked(null); }}>{c.name}</button>)}
        </div>
        <div className="segments" role="group" aria-label="Picture">
          <button type="button" aria-pressed={shown === 'footage'} onClick={() => setShown('footage')}>Footage</button>
          <button type="button" aria-pressed={shown === '3d'} onClick={() => setShown('3d')}>3D</button>
        </div>
      </header>
      <div className="demo__picture">
        <Viewer call={call} teams={teams} view={view} turn={turn} attacker={attacker} hover={hover} onPick={pick} onHover={setHover} />
        {shown === 'footage' && call !== null ? <div className="demo__footage"><Frame call={call} teams={teams} fit="meet" plane people="teams" attacker={attacker} onPick={pick} /></div> : null}
        {shown === '3d' ? (
          <div className="demo__views segments" role="group" aria-label="View">
            {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === view} onClick={() => { setView(v.id); setTurn((n) => n + 1); }}>{v.name}</button>)}
          </div>
        ) : null}
      </div>
      {call !== null && teams !== null && attacker !== null ? <Panel call={call} teams={teams} picked={attacker} onPick={setPicked} /> : <aside className="panel" />}
    </section>
  );
}

const FEATURES: readonly (readonly [string, string])[] = [
  ['Works from one ordinary video', 'A TV broadcast is enough. The camera is worked out from the lines painted on the pitch.'],
  ['Every player as a body', 'Heads, shoulders, knees and feet are placed in 3D, so the line is drawn from the part that counts and not from a box round the player.'],
  ['A ± on every distance', 'You see how far the measurement could be off. When the gap is smaller than that, the app says it is too close to tell.'],
  ['Every step can be corrected', 'Move a pitch line, change a team, add a missed defender. Only what depends on it is worked out again.'],
  ['Finds the pass for you', 'It searches the clip for touches of the ball and offers the frames, or you go to the frame yourself.'],
  ['Something to show', 'Save the 3D as a picture, or a one-page PDF with the footage, the line and your conclusion.'],
];
const STEPS: readonly (readonly [string, string, string])[] = [
  ['moment', 'Choose the moment', 'Open a video and stop where the ball is played.'],
  ['teams', 'Check what it found', 'The pitch, the players, the ball and the teams, one step at a time.'],
  ['offside', 'Read the answer', 'The line, everyone’s distance to it, and the 3D from any side.'],
];

mount(
  <div className="page">
    <header className="top">
      <a className="top__name" href="#top">{APP}</a>
      <nav aria-label="Page"><a href="#features">Features</a><a href="#how">How it works</a><a href="#get">Website or download</a></nav>
      <Buttons />
    </header>
    <main id="top">
      <section className="hero">
        <h1>See the offside from any angle</h1>
        <p>Turn one video of a match into a 3D scene, with the offside line and every attacker’s distance to it. Free, on the web or on your computer.</p>
        <Buttons large />
      </section>
      <Demo />
      <p className="demo__note">This is the app’s own viewer, on real calls. Drag to look around, and double-click a player to go closer.</p>

      <section className="block" id="features">
        <h2>What it does</h2>
        <dl className="features">{FEATURES.map(([name, text]) => <div key={name}><dt>{name}</dt><dd>{text}</dd></div>)}</dl>
      </section>

      <section className="block" id="how">
        <h2>From video to answer in a few minutes</h2>
        <ol className="steps">
          {STEPS.map(([shot, name, text]) => <li key={shot}><img src={appShot(shot)} alt={`The app at this step: ${name.toLowerCase()}`} loading="lazy" /><h3>{name}</h3><p>{text}</p></li>)}
        </ol>
      </section>

      <section className="block" id="get">
        <h2>Two ways to use it, both free</h2>
        <div className="ways">
          <article>
            <h3>On the website</h3>
            <p>The quickest way to try it. Nothing to install.</p>
            <ul><li>Upload a clip of up to {WEBSITE.clip} and {WEBSITE.size}</li><li>{WEBSITE.perDay}</li><li>Your calls are saved in your browser</li></ul>
            <WebLink className="button button--main">Use the website</WebLink>
          </article>
          <article>
            <h3>On your computer</h3>
            <p>For whole matches, and as many calls as you like.</p>
            <ul><li>Opens videos of any length, where they are</li><li>Nothing is uploaded</li><li>Projects are files you keep, share and move</li></ul>
            <DownloadLink className="button">Download for Windows</DownloadLink>
          </article>
        </div>
      </section>

      <section className="block questions">
        <h2>Questions</h2>
        {QUESTIONS.map(([q, a]) => <details key={q}><summary>{q}</summary><p>{a}</p></details>)}
      </section>

      <section className="last">
        <h2>Got a call you still argue about?</h2>
        <Buttons large />
      </section>
    </main>
    <footer><span>{APP}</span><span>Free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
  </div>,
  { long: true },
);
