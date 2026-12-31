/** Light: a finished call in 3D at the top, and "How it works" is a second call whose four pictures visitors can use as they come to them. */
import { useState, type ReactNode } from 'react';
import { distance, plusMinus, sideOf, VERDICT } from '../../src/app/format';
import { badgeOf } from '../../src/app/people';
import type { View } from '../../src/app/incident/views';
import { useCall, useKits, type Call } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS } from '../_shared/landing/facts';
import { FitFrame, useFit } from '../_shared/landing/fit';
import { Frame } from '../_shared/landing/Frame';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { CHOSEN_FRAME, isPass, Moment, offBy, Scrub } from '../_shared/landing/moment';
import { Compare, Range, Shot } from '../_shared/landing/parts';
import { Viewer } from '../_shared/landing/Viewer';
import { mount } from '../_shared/mount';
import './style.css';

const VIEWS: readonly { readonly id: View; readonly name: string }[] = [
  { id: 'behind', name: 'Pitchside' }, { id: 'line', name: 'Along the line' }, { id: 'side', name: 'Side on' }, { id: 'top', name: 'Above' },
];

const Buttons = () => (
  <div className="buttons">
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

/** The 3D with buttons for where it is seen from. */
function Turnable({ call, attacker, start, onPick }: { readonly call: Call | null; readonly attacker: string | null; readonly start: View; readonly onPick?: (key: string) => void }) {
  const teams = useKits(call);
  const [view, setView] = useState(start);
  const [turn, setTurn] = useState(0);
  return (
    <div className="turnable">
      <Viewer call={call} teams={teams} view={view} turn={turn} attacker={attacker} onPick={onPick} />
      <div className="views" role="group" aria-label="View">
        {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === view} onClick={() => { setView(v.id); setTurn((n) => n + 1); }}>{v.name}</button>)}
      </div>
    </div>
  );
}

function Hero() {
  const call = useCall('behind');
  const a = call?.attackers[0];
  return (
    <section className="hero">
      <div>
        <h1>Offside or not, and by how much?</h1>
        <p>{APP} rebuilds the moment of the pass in 3D from one video of the match, and measures every attacker against the line.</p>
        <Buttons />
        <p className="hero__small">Free, with no account.</p>
      </div>
      <figure>
        <div className="picture"><Turnable call={call} attacker={a?.key ?? null} start="behind" /></div>
        <figcaption>{a ? <>A real call: <strong>{distance(a.margin_m)} {sideOf(a.margin_m)}</strong>, give or take {plusMinus(a.uncertainty.range_m).slice(1)}. Drag to look round.</> : ' '}</figcaption>
      </figure>
    </section>
  );
}

function Step({ n, name, text, picture, app, children }: { readonly n: number; readonly name: string; readonly text: string; readonly picture: ReactNode; readonly app: string; readonly children: ReactNode }) {
  return (
    <li className="step">
      <div className="step__head"><h3><b>{n}</b>{name}</h3><p>{text}</p></div>
      <div className="picture">{picture}</div>
      <div className="step__do">
        {children}
        <p className="step__app"><strong>In the app</strong> {app}</p>
      </div>
    </li>
  );
}

function MomentStep() {
  const [frame, setFrame] = useState(CHOSEN_FRAME - 6);
  const off = offBy(frame);
  const right = isPass(frame);
  return (
    <Step
      n={1} name="Stop at the pass" picture={<Moment frame={frame} />}
      text="Offside is judged at the moment a teammate plays the ball. Move to the frame where the boot meets it."
      app="It finds the touches of the ball by itself and offers you the frames."
    >
      <Scrub frame={frame} onFrame={setFrame} />
      <p className="said" data-right={right || undefined} role="status">
        {right ? 'That is the one: the boot is on the ball.' : `${Math.abs(off)} ${Math.abs(off) === 1 ? 'frame' : 'frames'} ${off < 0 ? 'early' : 'late'}. A sprinting player covers about 30 cm in each.`}
      </p>
    </Step>
  );
}

function PitchStep({ call }: { readonly call: Call | null }) {
  const { by, setBy, fits, fit, knock } = useFit();
  return (
    <Step
      n={2} name="Line up the pitch"
      text="The painted lines tell the app where the camera stood, and so where every metre of grass is. These blue ones are off: drag the ring onto the painted corner."
      app="It finds the lines by itself. You only drag when one is off."
      picture={call !== null ? <FitFrame call={call} by={by} onBy={setBy} /> : null}
    >
      <p className="said" data-right={fits || undefined} role="status">{fits ? 'They fit. Now a pixel in the picture is a place on the pitch.' : 'Not on the paint yet.'}</p>
      <button type="button" className="button" onClick={fits ? knock : fit}>{fits ? 'Knock them off again' : 'Fit them for me'}</button>
    </Step>
  );
}

const WHO = ['Making the run', 'Wide, at the bottom left', 'Behind the passer'];

/** The last two steps share whoever is picked. */
function PlayerAndAnswer({ call }: { readonly call: Call | null }) {
  const teams = useKits(call);
  const [picked, setPicked] = useState<string | null>(null);
  const a = call?.attackers.find((m) => m.key === picked) ?? call?.attackers[0] ?? null;
  const pick = (key: string) => { if (call?.attackers.some((m) => m.key === key)) setPicked(key); };
  const nameOf = (key: string) => badgeOf(call!.scene.selection.people.find((p) => p.key === key)!);
  return (
    <>
      <Step
        n={3} name="Choose who to check"
        text="Gold is attacking the goal on the left. Click a gold player in the picture, or here."
        app="Players are found, numbered and put into teams by their shirts. Swap or add anyone it got wrong."
        picture={call !== null ? <Frame call={call} teams={teams} fit="meet" people="teams" attacker={a?.key} onPick={pick} label="The frame, with everyone numbered" /> : null}
      >
        <div className="who" role="group" aria-label="Attackers">
          {call?.attackers.map((m, i) => <button key={m.key} type="button" aria-pressed={m.key === a?.key} onClick={() => setPicked(m.key)}><b>{nameOf(m.key)}</b>{WHO[i]}</button>)}
        </div>
      </Step>
      <Step
        n={4} name="Read the answer"
        text="Everyone is rebuilt as a body, and the line goes up at the second-last defender. The part of the player nearest the goal is what counts."
        app="Every attacker is measured at once, and the result can be saved as a picture or a one-page PDF."
        picture={<Turnable call={call} attacker={a?.key ?? null} start="behind" onPick={pick} />}
      >
        {a !== null ? (
          <div className="answer" aria-live="polite">
            <p data-verdict={a.classification}>Player {nameOf(a.key)}: {VERDICT[a.classification].toLowerCase()}</p>
            <p><strong>{distance(a.margin_m)}</strong> {sideOf(a.margin_m)}</p>
            <Range m={a.margin_m} range={a.uncertainty.range_m} />
            <p>Measured at the {a.leading.point.part}. It could be off by {plusMinus(a.uncertainty.range_m)}.</p>
          </div>
        ) : null}
      </Step>
    </>
  );
}

function How() {
  const call = useCall('beyond');
  return (
    <section className="how" id="how">
      <h2>How it works: do one yourself</h2>
      <p>The app does these four steps for you and asks you to check them. Here is a real call to try them on. Every picture works.</p>
      <ol>
        <MomentStep />
        <PitchStep call={call} />
        <PlayerAndAnswer call={call} />
      </ol>
      <div className="own">
        <div><h3>Now try your own clip</h3><p>The website needs nothing but a browser.</p></div>
        <Buttons />
      </div>
    </section>
  );
}

const CARDS: readonly { readonly shot: string; readonly crop: readonly [number, number, number, number]; readonly alt: string; readonly name: string; readonly text: string }[] = [
  { shot: 'offside', crop: [1920, 474, 480, 360], alt: 'A list of body parts, each with its distance: left foot 112 cm, head 75 cm', name: 'Every body part measured', text: 'Head, shoulders, knees and feet each have their own distance to the line.' },
  { shot: 'moment', crop: [0, 500, 384, 288], alt: 'A list of the passes found, with their times and how sure the app is', name: 'Passes found for you', text: 'It searches the video for touches of the ball and lists them with their times.' },
  { shot: 'matchday', crop: [540, 380, 1000, 750], alt: 'The Matchday view, an attacker 112 cm beyond the line', name: 'A picture to show', text: 'Put the result on a full screen, save it, or keep it as a one-page report.' },
];
const ALSO: readonly (readonly [string, string])[] = [
  ['A ± on every distance', 'When the gap is smaller than what it could be off by, the app says it is too close to tell.'],
  ['Undo, redo, go back', 'Correct any step. Only what depends on it is worked out again.'],
  ['Any goal, either side', 'It works out who is attacking and which way.'],
  ['Calls you can pass on', 'Export a call as one file and open it on another computer.'],
];

mount(
  <>
    <header className="top">
      <a className="top__name" href="#start">{APP}</a>
      <nav aria-label="Page"><a href="#how">How it works</a><a href="#features">Features</a><a href="#compare">Website or download</a><a href="#questions">Questions</a></nav>
      <Buttons />
    </header>
    <main id="start">
      <Hero />
      <How />
      <section className="features" id="features">
        <h2>Features</h2>
        <ul className="cards">{CARDS.map((c) => <li key={c.shot}><Shot name={c.shot} crop={c.crop} alt={c.alt} /><h3>{c.name}</h3><p>{c.text}</p></li>)}</ul>
        <dl>{ALSO.map(([name, text]) => <div key={name}><dt>{name}</dt><dd>{text}</dd></div>)}</dl>
      </section>
      <section className="compare" id="compare">
        <h2>Website or download?</h2>
        <p>The same app, free both ways. Start with the website, and take the download when you want whole matches.</p>
        <Compare />
      </section>
      <section className="questions" id="questions">
        <h2>Common questions</h2>
        <dl>{QUESTIONS.map(([q, a]) => <div key={q}><dt>{q}</dt><dd>{a}</dd></div>)}</dl>
      </section>
      <section className="last">
        <h2>Got a call you still argue about?</h2>
        <Buttons />
      </section>
    </main>
    <footer><span>{APP}, free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
