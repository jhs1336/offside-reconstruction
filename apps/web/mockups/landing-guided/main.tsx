/** A landing page that is mostly a very small version of the app: one real call, worked through in four steps. */
import { useEffect, useRef, useState } from 'react';
import { distance, plusMinus, sideOf, VERDICT } from '../../src/app/format';
import type { View } from '../../src/app/incident/views';
import { CHOSEN_FRAME, frames, frameUrl } from '../_shared/data';
import { useBodies, useCall, type Call } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS, WEBSITE } from '../_shared/landing/facts';
import { Frame } from '../_shared/landing/Frame';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { Viewer } from '../_shared/landing/Viewer';
import { mount } from '../_shared/mount';
import './style.css';

const STEPS = ['Moment', 'Pitch', 'Player', 'Answer'] as const;
const VIEWS: readonly { readonly id: View; readonly name: string }[] = [
  { id: 'behind', name: 'Pitchside' }, { id: 'line', name: 'Along the line' }, { id: 'side', name: 'Side on' }, { id: 'top', name: 'Above' },
];
const FIRST = frames[0].n;
const LAST = frames[frames.length - 1].n;

const Buttons = () => (
  <div className="buttons">
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

function Moment({ frame, onFrame, onNext }: { readonly frame: number; readonly onFrame: (n: number) => void; readonly onNext: () => void }) {
  const [asked, setAsked] = useState(false);
  const off = frame - CHOSEN_FRAME;
  // They still touch one frame later.
  const right = off === 0 || off === 1;
  return (
    <div className="task">
      <h3>Stop where the boot meets the ball</h3>
      <p>Offside is judged at the moment a teammate plays the ball. Here it rolls to the gold player on the edge of the box.</p>
      <label className="scrub">
        <span>Frame {frame - FIRST + 1} of {frames.length}</span>
        <input type="range" min={FIRST} max={LAST} value={frame} onChange={(e) => { onFrame(Number(e.target.value)); setAsked(false); }} />
      </label>
      <div className="nudge">
        <button type="button" className="button" disabled={frame === FIRST} onClick={() => { onFrame(frame - 1); setAsked(false); }}>Back one</button>
        <button type="button" className="button" disabled={frame === LAST} onClick={() => { onFrame(frame + 1); setAsked(false); }}>On one</button>
      </div>
      <div className="said" role="status">
        {asked && !right ? <p>{Math.abs(off)} {Math.abs(off) === 1 ? 'frame' : 'frames'} {off < 0 ? 'early' : 'late'}. A sprinting player covers about 30 cm in each one, so the app shows you the touches it finds.</p> : null}
        {asked && right ? <p>That is the one.</p> : null}
      </div>
      {asked && !right ? (
        <button type="button" className="button button--main" onClick={() => { onFrame(CHOSEN_FRAME); onNext(); }}>Go to the right frame</button>
      ) : (
        <button type="button" className="button button--main" onClick={() => { if (right) onNext(); else setAsked(true); }}>Use this frame</button>
      )}
    </div>
  );
}

function Try() {
  const call = useCall('beyond');
  // Fetched while the first steps are done, so that the last one starts at once.
  useBodies('beyond');
  const [step, setStep] = useState(0);
  const [reached, setReached] = useState(0);
  const [frame, setFrame] = useState(FIRST + 1);
  const [picked, setPicked] = useState<string | null>(null);
  const [landed, setLanded] = useState(false);
  const [view, setView] = useState<View>('behind');
  const [turn, setTurn] = useState(0);
  const task = useRef<HTMLDivElement>(null);
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const go = (to: number) => {
    setStep(to);
    setReached((r) => Math.max(r, to));
    if (to > 0) setFrame(CHOSEN_FRAME);
    if (to < 3) setLanded(false);
  };
  // What to do next is read out, and stays under the keyboard, when the step changes.
  const first = useRef(true);
  useEffect(() => {
    if (first.current) { first.current = false; return; }
    task.current?.focus({ preventScroll: true });
  }, [step]);
  const attacker = call?.attackers.find((a) => a.key === picked) ?? null;
  const flying = step === 3 && !landed && !still;
  return (
    <section className="try" id="try" aria-label="Try one call">
      <ol className="try__steps">
        {STEPS.map((name, i) => (
          <li key={name}>
            <button type="button" aria-current={i === step ? 'step' : undefined} data-done={i < reached || undefined} disabled={i > reached} onClick={() => go(i)}><b>{i + 1}</b>{name}</button>
          </li>
        ))}
      </ol>
      <div className="try__picture">
        {step === 0 ? <img src={frameUrl(frame)} alt={`Frame ${frame - FIRST + 1} of the clip`} /> : null}
        {(step === 1 || step === 2) && call !== null ? (
          <Frame call={call} fit="meet" lines={step === 1} lineColour="#4db1ff" people={step === 2 ? 'teams' : 'none'} attacker={picked}
            onPick={step === 2 ? (key) => { if (call.attackers.some((a) => a.key === key)) setPicked(key); } : undefined} />
        ) : null}
        {step === 3 ? (
          <Viewer call={call} view={view} turn={turn} attacker={picked} flight={flying ? { kind: 'offside', going: true, onEnd: () => setLanded(true) } : null}
            onPick={(key) => { if (call?.attackers.some((a) => a.key === key)) setPicked(key); }} />
        ) : null}
        {flying ? <button type="button" className="button try__skip" onClick={() => setLanded(true)}>Skip</button> : null}
        {step === 3 && !flying ? (
          <div className="try__views" role="group" aria-label="View">
            {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === view} onClick={() => { setView(v.id); setTurn((n) => n + 1); }}>{v.name}</button>)}
          </div>
        ) : null}
      </div>
      <div className="try__task" ref={task} tabIndex={-1}>
        {step === 0 ? <Moment frame={frame} onFrame={setFrame} onNext={() => go(1)} /> : null}
        {step === 1 ? (
          <div className="task">
            <h3>Do the blue lines sit on the painted ones?</h3>
            <p>The app found the pitch in the picture by itself. This tells it where the camera stood, and where every metre of grass is.</p>
            <p>In the app you can drag a line that is off. These are fine.</p>
            <button type="button" className="button button--main" onClick={() => go(2)}>The lines fit</button>
          </div>
        ) : null}
        {step === 2 ? (
          <div className="task">
            <h3>Which gold player do you want to check?</h3>
            <p>Gold attacks the goal on the left. Click a player in the picture, or here.</p>
            <div className="choices">
              {call?.attackers.map((a, i) => (
                <button key={a.key} type="button" aria-pressed={a.key === picked} onClick={() => setPicked(a.key)}>
                  <b>{Number(a.key.slice(-3)) + 1}</b>{['Making the run', 'Wide, at the bottom left', 'Behind the passer'][i]}
                </button>
              ))}
            </div>
            <button type="button" className="button button--main" disabled={picked === null} onClick={() => { setLanded(false); go(3); }}>Show the answer in 3D</button>
          </div>
        ) : null}
        {step === 3 && attacker !== null ? <Answer attacker={attacker} waiting={flying} /> : null}
      </div>
    </section>
  );
}

function Answer({ attacker: a, waiting }: { readonly attacker: Call['attackers'][number]; readonly waiting: boolean }) {
  if (waiting) return <div className="task"><h3>From the footage into the 3D</h3><p>Everyone in the picture has been rebuilt as a body, standing where they stood.</p></div>;
  return (
    <div className="task">
      <p className="verdict" data-verdict={a.classification}>{VERDICT[a.classification]}</p>
      <p className="margin"><strong>{distance(a.margin_m)}</strong> {sideOf(a.margin_m)}</p>
      <p>Measured at the {a.leading.point.part}. It could be off by {plusMinus(a.uncertainty.range_m)}, {a.classification === 'indeterminate' ? 'which is too much to tell' : 'which does not change the answer'}.</p>
      <div className="task__next">
        <h3>Now try your own clip</h3>
        <Buttons />
      </div>
    </div>
  );
}

const POINTS: readonly (readonly [string, string])[] = [
  ['You check, it measures', 'The app does each step and shows you what it found. If something is wrong you put it right, and the rest follows.'],
  ['Whole bodies, not dots', 'Every player is rebuilt in 3D, so a knee or a shoulder can decide it, as in the laws of the game.'],
  ['Honest about close ones', 'Each distance comes with how far it could be off. If that is more than the gap, the answer is “too close to tell”.'],
];

mount(
  <>
    <header className="top">
      <a className="top__name" href="#start">{APP}</a>
      <Buttons />
    </header>
    <main id="start">
      <section className="hero">
        <h1>Was it offside? Check it yourself.</h1>
        <p>{APP} turns a video of a match into a 3D scene and measures how far each attacker is from the line. Here is a real call. It takes about a minute.</p>
      </section>
      <Try />
      <section className="points">{POINTS.map(([name, text]) => <div key={name}><h2>{name}</h2><p>{text}</p></div>)}</section>
      <section className="get">
        <h2>Use it on your own videos</h2>
        <p>Free, with no account. Pick whichever suits you.</p>
        <div className="get__ways">
          <article>
            <h3>Website</h3>
            <p>Good for one quick call. Upload a clip of up to {WEBSITE.clip} ({WEBSITE.size}), {WEBSITE.perDay}. Your calls are saved in your browser.</p>
            <WebLink className="button button--main">Use the website</WebLink>
          </article>
          <article>
            <h3>Windows app</h3>
            <p>Good for whole matches and as many calls as you like. Videos stay on your computer. An NVIDIA or Intel graphics card makes it faster.</p>
            <DownloadLink className="button">Download for Windows</DownloadLink>
          </article>
        </div>
      </section>
      <section className="questions">
        <h2>Common questions</h2>
        <dl>{QUESTIONS.map(([q, a]) => <div key={q}><dt>{q}</dt><dd>{a}</dd></div>)}</dl>
      </section>
    </main>
    <footer><span>{APP}, free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
