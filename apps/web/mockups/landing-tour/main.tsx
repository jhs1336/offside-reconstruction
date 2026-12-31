/** Dark, close to the app: a window at the top takes visitors through one real call, and is then the app's own viewer. */
import { useEffect, useRef, useState } from 'react';
import '@fontsource-variable/archivo/standard.css';
import { distance, plusMinus, sideOf, signed, VERDICT } from '../../src/app/format';
import { badgeOf, paintOf, type Teams } from '../../src/app/people';
import { VIEWS, type View } from '../../src/app/incident/views';
import { useBodies, useCall, useKits, type Call, type CallId } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS } from '../_shared/landing/facts';
import { Frame } from '../_shared/landing/Frame';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { CHOSEN_FRAME, FIRST, isPass, Moment, offBy, Scrub } from '../_shared/landing/moment';
import { Compare, Range, Shot } from '../_shared/landing/parts';
import { Viewer } from '../_shared/landing/Viewer';
import { mount } from '../_shared/mount';
import './style.css';

const STEPS = ['Moment', 'Pitch', 'Player', 'Answer'] as const;
const CALLS: readonly { readonly id: CallId; readonly name: string }[] = [
  { id: 'beyond', name: 'Beyond the line' },
  { id: 'behind', name: 'Behind the line' },
  { id: 'close', name: 'Too close' },
];
const WHO = ['Making the run', 'Wide, at the bottom left', 'Behind the passer'];

const Buttons = ({ large = false }: { readonly large?: boolean }) => (
  <div className="buttons" data-large={large || undefined}>
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

/** What the window shows once the steps are done. */
interface Look {
  readonly id: CallId;
  readonly view: View;
  readonly shown: '3d' | 'footage';
}
const START: Look = { id: 'beyond', view: 'behind', shown: '3d' };

function Task({ step, frame, call, picked, onFrame, onPick, onStep }: {
  readonly step: number;
  readonly frame: number;
  readonly call: Call | null;
  readonly picked: string | null;
  readonly onFrame: (n: number) => void;
  readonly onPick: (key: string) => void;
  readonly onStep: (n: number) => void;
}) {
  /** The frame that was tried last, right or not. */
  const [tried, setTried] = useState<number | null>(null);
  const off = offBy(frame);
  if (step === 0) {
    const wrong = tried === frame && !isPass(frame);
    return (
      <>
        <h2>Stop where the boot meets the ball</h2>
        <p>Offside is judged at the moment a teammate plays the ball. Here it goes to the gold player on the edge of the box.</p>
        <Scrub frame={frame} onFrame={onFrame} />
        <p className="task__said" role="status">{wrong ? `${Math.abs(off)} ${Math.abs(off) === 1 ? 'frame' : 'frames'} ${off < 0 ? 'early' : 'late'}. A sprinting player covers about 30 cm in each one, so the app looks for the touches itself and shows you the frames.` : null}</p>
        {wrong
          ? <button type="button" className="button button--main" onClick={() => onStep(1)}>Go to the right frame</button>
          : <button type="button" className="button button--main" onClick={() => { if (isPass(frame)) onStep(1); else setTried(frame); }}>Use this frame</button>}
      </>
    );
  }
  if (step === 1) {
    return (
      <>
        <h2>Do the blue lines sit on the painted ones?</h2>
        <p>The app found the pitch by itself. From this it knows where the camera stood, and where every metre of grass is.</p>
        <p>In the app you can drag a line that is off. These are fine.</p>
        <button type="button" className="button button--main" onClick={() => onStep(2)}>The lines fit</button>
      </>
    );
  }
  if (step === 2) {
    return (
      <>
        <h2>Who do you want to check?</h2>
        <p>Gold attacks the goal on the left. Click a gold player in the picture, or here.</p>
        <div className="task__who">
          {call?.attackers.map((a, i) => (
            <button key={a.key} type="button" aria-pressed={a.key === picked} onClick={() => onPick(a.key)}>
              <b>{badgeOf(call.scene.selection.people.find((p) => p.key === a.key)!)}</b>{WHO[i]}
            </button>
          ))}
        </div>
        <button type="button" className="button button--main" disabled={picked === null} onClick={() => onStep(3)}>Show the answer in 3D</button>
      </>
    );
  }
  return (
    <>
      <h2>From the footage into the 3D</h2>
      <p>Everyone in the picture has been rebuilt as a body, standing where they stood.</p>
    </>
  );
}

function Answer({ call, teams, picked, onPick }: { readonly call: Call; readonly teams: Teams; readonly picked: string | null; readonly onPick: (key: string) => void }) {
  const a = call.attackers.find((m) => m.key === picked) ?? call.attackers[0];
  const who = (key: string) => call.scene.selection.people.find((p) => p.key === key)!;
  return (
    <div className="answer">
      <div aria-live="polite">
        <p className="answer__verdict" data-verdict={a.classification}>{VERDICT[a.classification]}</p>
        <p className="answer__margin"><strong>{distance(a.margin_m)}</strong> {sideOf(a.margin_m)}</p>
        <Range m={a.margin_m} range={a.uncertainty.range_m} />
        <dl>
          <div><dt>Could be off by</dt><dd>{plusMinus(a.uncertainty.range_m)}</dd></div>
          <div><dt>Decided by</dt><dd>{a.leading.point.part}</dd></div>
        </dl>
      </div>
      <ul aria-label="Attackers">
        {call.attackers.slice(0, 3).map((m) => {
          const { fill, ink } = paintOf(who(m.key), teams);
          return (
            <li key={m.key}>
              <button type="button" aria-pressed={m.key === a.key} onClick={() => onPick(m.key)}>
                <b style={{ background: fill, color: ink }}>{badgeOf(who(m.key))}</b>Player {badgeOf(who(m.key))}<span>{signed(m.margin_m)}</span>
              </button>
            </li>
          );
        })}
      </ul>
      <div className="answer__next">
        <h2>Now try your own clip</h2>
        <WebLink className="button button--main">Use the website</WebLink>
        <DownloadLink className="button">Download for Windows</DownloadLink>
      </div>
    </div>
  );
}

const FEATURES: readonly { readonly name: string; readonly text: string; readonly show: string; readonly look: Partial<Look> }[] = [
  { name: 'Any angle you like', text: 'Look along the offside line, side on, from above, or from where the TV camera stood.', show: 'Look along the line', look: { view: 'line' } },
  { name: 'A ± on every distance', text: 'You see how far a measurement could be off. When the gap is smaller than that, the app says it is too close to tell.', show: 'See a call too close to tell', look: { id: 'close' } },
  { name: 'Whole bodies, not dots', text: 'Heads, shoulders, knees and feet are placed in 3D, and the part furthest forward decides.', show: 'See a player side on', look: { view: 'side' } },
  { name: 'Drawn on the footage too', text: 'The same line and numbers lie over the frame itself, so you can hold the 3D against what you saw.', show: 'See it on the footage', look: { shown: 'footage' } },
];
const MORE: readonly { readonly shot: string; readonly crop: readonly [number, number, number, number]; readonly alt: string; readonly name: string; readonly text: string }[] = [
  { shot: 'moment', crop: [760, 1236, 500, 262], alt: 'The strip of frames around the pass, with the chosen one marked', name: 'Finds the pass for you', text: 'It searches the clip for touches of the ball and lays out the frames around each one.' },
  { shot: 'teams', crop: [1915, 84, 485, 254], alt: 'Menus for the attacking team and its direction, beside the numbered players', name: 'Every step can be corrected', text: 'Move a pitch line, change a team, add a missed defender. Only what depends on it is worked out again.' },
  { shot: 'matchday', crop: [30, 1040, 880, 461], alt: 'The Matchday view: 112 cm beyond the line, across the 3D pitch', name: 'Something to show', text: 'Put the result on a full screen, save it as a picture, or keep a one-page PDF with your conclusion.' },
];
const HOW: readonly (readonly [string, string, string])[] = [
  ['Moment', 'Open a video and stop at the pass.', 'Finds the touches of the ball and offers the frames.'],
  ['Pitch', 'Look whether the lines match, and drag one that does not.', 'Finds the painted lines and works out where the camera stood.'],
  ['Players', 'Add anyone it missed, or swap a team.', 'Finds everyone and the ball, sorts the teams, and rebuilds each player in 3D.'],
  ['Answer', 'Look round, and make your decision.', 'Draws the line and measures every attacker to it.'],
];

function Page() {
  const [step, setStep] = useState(0);
  const [frame, setFrame] = useState(FIRST + 1);
  const [picked, setPicked] = useState<string | null>(null);
  /** The steps are done, or were left out: the window is the viewer now. */
  const [free, setFree] = useState(false);
  const [look, setLook] = useState(START);
  const [turn, setTurn] = useState(0);
  const [hover, setHover] = useState<string | null>(null);
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const call = useCall(look.id);
  const teams = useKits(call);
  // Fetched while the first steps are done, so that the last one starts at once.
  useBodies('beyond');
  const demo = useRef<HTMLElement>(null);
  const panel = useRef<HTMLElement>(null);

  const goTo = (n: number) => {
    setStep(n);
    if (n > 0) setFrame(CHOSEN_FRAME);
    if (n === 3 && still) setFree(true);
  };
  const open = (to: Partial<Look>) => {
    setFree(true);
    setStep(3);
    setPicked(null);
    setLook({ ...START, ...to });
    setTurn((t) => t + 1);
    demo.current?.scrollIntoView({ block: 'start' });
  };
  const restart = () => {
    setFree(false);
    setStep(0);
    setFrame(FIRST + 1);
    setPicked(null);
    setLook(START);
  };
  // What to do next is read out, and stays under the keyboard, when the step changes.
  const first = useRef(true);
  useEffect(() => {
    if (first.current) first.current = false;
    else panel.current?.focus({ preventScroll: true });
  }, [step]);

  const flying = step === 3 && !free;
  const attacker = call?.attackers.find((m) => m.key === picked)?.key ?? call?.attackers[0].key ?? null;
  const pick = (key: string) => { if (call?.attackers.some((m) => m.key === key)) setPicked(key); };
  return (
    <div className="page">
      <header className="top">
        <a className="top__name" href="#top">{APP}</a>
        <nav aria-label="Page"><a href="#how">How it works</a><a href="#features">Features</a><a href="#compare">Website or download</a><a href="#questions">Questions</a></nav>
        <Buttons />
      </header>
      <main id="top">
        <section className="hero">
          <h1>Check the offside yourself</h1>
          <p>Turn one video of a match into a 3D scene, with the offside line and every attacker’s distance to it. Free, on the web or on Windows. Start with this real call: it takes about a minute.</p>
        </section>

        <section className="demo" ref={demo} aria-label="Try one call">
          <header className="demo__bar">
            {free ? (
              <>
                <div className="segments" role="group" aria-label="Call">
                  {CALLS.map((c) => <button key={c.id} type="button" aria-pressed={c.id === look.id} onClick={() => { setLook({ ...look, id: c.id }); setPicked(null); }}>{c.name}</button>)}
                </div>
                <button type="button" className="quiet" onClick={restart}>Do the steps again</button>
                <div className="segments" role="group" aria-label="Picture">
                  <button type="button" aria-pressed={look.shown === 'footage'} onClick={() => setLook({ ...look, shown: 'footage' })}>Footage</button>
                  <button type="button" aria-pressed={look.shown === '3d'} onClick={() => setLook({ ...look, shown: '3d' })}>3D</button>
                </div>
              </>
            ) : (
              <>
                <ol className="demo__steps">
                  {STEPS.map((name, i) => (
                    <li key={name}><button type="button" aria-current={i === step ? 'step' : undefined} data-done={i < step || undefined} disabled={i >= step} onClick={() => goTo(i)}><b>{i + 1}</b>{name}</button></li>
                  ))}
                </ol>
                <button type="button" className="quiet" onClick={() => open({})}>{flying ? 'Skip the flight' : 'Skip to the 3D'}</button>
              </>
            )}
          </header>
          <div className="demo__picture">
            {step === 0 ? <Moment frame={frame} /> : null}
            {(step === 1 || step === 2) && call !== null ? (
              <Frame call={call} teams={teams} fit="meet" lines={step === 1} lineColour="#4db1ff" people={step === 2 ? 'teams' : 'none'} attacker={picked} onPick={step === 2 ? pick : undefined} />
            ) : null}
            {step === 3 ? (
              <Viewer
                call={call} teams={teams} view={look.view} turn={turn} attacker={attacker} hover={hover} onPick={pick} onHover={setHover}
                flight={flying ? { kind: 'offside', going: true, onEnd: () => setFree(true) } : null}
              />
            ) : null}
            {free && look.shown === 'footage' && call !== null ? <div className="demo__footage"><Frame call={call} teams={teams} fit="meet" plane people="teams" attacker={attacker} onPick={pick} /></div> : null}
            {free && look.shown === '3d' ? (
              <div className="demo__views segments" role="group" aria-label="View">
                {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === look.view} onClick={() => { setLook({ ...look, view: v.id }); setTurn((t) => t + 1); }}>{v.name}</button>)}
              </div>
            ) : null}
          </div>
          <aside className="demo__panel" ref={panel} tabIndex={-1}>
            {free
              ? (call !== null && teams !== null ? <Answer call={call} teams={teams} picked={attacker} onPick={setPicked} /> : null)
              : <div className="task"><Task step={step} frame={frame} call={call} picked={picked} onFrame={setFrame} onPick={setPicked} onStep={goTo} /></div>}
          </aside>
        </section>
        <p className="demo__note">{free ? 'This is the app’s own viewer. Drag to look round, and double-click a player to go closer.' : 'A real call, with the numbers the app gave.'}</p>

        <section className="block" id="how">
          <h2>How it works</h2>
          <p className="block__lead">The same four steps on your own video, in a few minutes. The app does the work and you check it.</p>
          <table className="how">
            <thead><tr><th scope="col">Step</th><th scope="col">The app</th><th scope="col">You</th></tr></thead>
            <tbody>{HOW.map(([name, you, app], i) => <tr key={name}><th scope="row"><b>{i + 1}</b>{name}</th><td>{app}</td><td>{you}</td></tr>)}</tbody>
          </table>
        </section>

        <section className="block" id="features">
          <h2>Features</h2>
          <ul className="features">
            {FEATURES.map((f) => <li key={f.name}><h3>{f.name}</h3><p>{f.text}</p><button type="button" className="button" onClick={() => open(f.look)}>{f.show}</button></li>)}
          </ul>
          <ul className="more">
            {MORE.map((m) => <li key={m.shot}><Shot name={m.shot} crop={m.crop} alt={m.alt} /><h3>{m.name}</h3><p>{m.text}</p></li>)}
          </ul>
        </section>

        <section className="block" id="compare">
          <h2>Website or download?</h2>
          <p className="block__lead">It is the same app, free both ways. Start with the website, and take the download when you want whole matches.</p>
          <Compare />
        </section>

        <section className="block questions" id="questions">
          <h2>Common questions</h2>
          <div>{QUESTIONS.map(([q, a]) => <details key={q}><summary>{q}</summary><p>{a}</p></details>)}</div>
        </section>

        <section className="last">
          <h2>Got a call you still argue about?</h2>
          <Buttons large />
        </section>
      </main>
      <footer><span>{APP}</span><span>Free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
    </div>
  );
}

mount(<Page />, { long: true });
