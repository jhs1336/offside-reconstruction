/** The visitor is the assistant referee: three real passes, flag up or down, and then the app's own 3D says how far it was. */
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { Rect } from '../../src/app/incident/flight-path';
import { distance, plusMinus } from '../../src/app/format';
import type { View } from '../../src/app/incident/views';
import { framePixel } from '../../src/scene/virtual-camera';
import { appShot, frameOf, leadOf, useBodies, useCall, useKits, type Call, type CallId } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS, WEBSITE } from '../_shared/landing/facts';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { Viewer } from '../_shared/landing/Viewer';
import { mount } from '../_shared/mount';
import './style.css';

const CALLS: readonly CallId[] = ['behind', 'shot', 'close'];
type Choice = 'up' | 'down';
type Phase = 'watch' | 'ask' | 'fly' | 'told';
const VIEWS: readonly { readonly id: View; readonly name: string }[] = [
  { id: 'behind', name: 'Pitchside' }, { id: 'line', name: 'Along the line' }, { id: 'top', name: 'Above' },
];

/** An assistant referee's flag, up or held down. */
function Flag({ way, small = false }: { readonly way: Choice; readonly small?: boolean }) {
  return (
    <svg className="mark" data-way={way} data-small={small || undefined} viewBox="0 0 100 100" aria-hidden="true">
      <g>
        <path d="M34 96V8" stroke="#000" strokeWidth="6" strokeLinecap="square" />
        <path d="M37 8h26v22H37zM63 30h26v22H63z" fill="#ffd21f" />
        <path d="M63 8h26v22H63zM37 30h26v22H37z" fill="#d8281e" />
        <path d="M37 8h52v44H37z" fill="none" stroke="#000" strokeWidth="4" />
      </g>
    </svg>
  );
}

/** Where the frame lies in a box: filling it, a little closer in, with the play as near the middle as its edges allow. */
function placed(call: Call | null, box: { readonly width: number; readonly height: number } | null): Rect | null {
  if (call === null || box === null || box.width === 0) return null;
  const k = Math.max(box.width / 1280, box.height / 720) * (box.width < 700 ? 1.05 : 1.3);
  const b = call.scene.selection.people.find((p) => p.key === call.attackers[0].key)!.box!;
  const [width, height] = [1280 * k, 720 * k];
  const within = (at: number, room: number, full: number) => Math.min(0, Math.max(room - full, room / 2 - at * k));
  return { x: within((b.x_min + b.x_max) / 2, box.width, width), y: within((b.y_min + b.y_max) / 2 + 10, box.height, height), width, height };
}

/** Round the player in question, on the grass. */
function Ring({ call }: { readonly call: Call }) {
  const path = useMemo(() => {
    const [x, , z] = call.scene.world.objects.find((o) => o.key === call.attackers[0].key)!.position_m;
    return Array.from({ length: 48 }, (_, i) => framePixel(call.scene.world.camera!, [x + 0.95 * Math.cos((i * Math.PI) / 24), 0, z + 0.95 * Math.sin((i * Math.PI) / 24)]))
      .map((p) => p!.map((v) => v.toFixed(1)).join(',')).join(' ');
  }, [call]);
  const b = call.scene.selection.people.find((p) => p.key === call.attackers[0].key)!.box!;
  const x = (b.x_min + b.x_max) / 2;
  return (
    <svg className="ring" viewBox="0 0 1280 720" aria-hidden="true">
      <polygon points={path} fill="none" stroke="#000" strokeWidth="6" />
      <polygon points={path} fill="none" stroke="#ffd21f" strokeWidth="3.5" />
      <path d={`M${x - 11} ${b.y_min - 24}h22l-11 15z`} fill="#ffd21f" stroke="#000" strokeWidth="2" />
    </svg>
  );
}

/** What the app says, set against the flag. */
function said(call: Call, choice: Choice): { readonly head: string; readonly text: string; readonly same: boolean | null } {
  const a = call.attackers[0];
  const [gap, off] = [distance(a.margin_m), plusMinus(a.uncertainty.range_m).slice(1)];
  const did = choice === 'up' ? 'You put the flag up' : 'You kept the flag down';
  if (a.classification === 'indeterminate') {
    return { head: 'Too close to tell', text: `The app measures ${gap} beyond the line, but it could be off by ${off}. It does not pick a side, and nobody could blame you either way.`, same: null };
  }
  const offside = a.classification === 'offside_position';
  const same = offside === (choice === 'up');
  return { head: `${offside ? 'Offside' : 'Onside'} by ${gap}`, text: `${did}, ${same ? 'and the app agrees' : 'but the app disagrees'}. It could be off by ${off}, which changes nothing here.`, same };
}

function Game() {
  const [at, setAt] = useState(0);
  const id = CALLS[Math.min(at, CALLS.length - 1)];
  const call = useCall(id);
  const teams = useKits(call);
  useBodies(id);
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [phase, setPhase] = useState<Phase>(still ? 'ask' : 'watch');
  const [choices, setChoices] = useState<readonly Choice[]>([]);
  const [worn, setWorn] = useState(false);
  const [view, setView] = useState<View>('behind');
  const [turn, setTurn] = useState(0);
  const over = at >= CALLS.length;
  const choice = choices[Math.min(at, CALLS.length - 1)] ?? null;

  const stage = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<{ readonly width: number; readonly height: number } | null>(null);
  useLayoutEffect(() => {
    const el = stage.current!;
    const sized = new ResizeObserver(() => setBox({ width: el.clientWidth, height: el.clientHeight }));
    sized.observe(el);
    return () => sized.disconnect();
  }, []);
  const rect = placed(call, box);

  const video = useRef<HTMLVideoElement>(null);
  const play = () => {
    setPhase('watch');
    if (video.current === null) return;
    video.current.currentTime = 0;
    // A browser that will not play by itself shows the frame it would have stopped on.
    video.current.play().catch(() => setPhase('ask'));
  };
  const decide = (c: Choice) => {
    setChoices((all) => [...all, c]);
    setWorn(false);
    setView('behind');
    setPhase(still ? 'told' : 'fly');
  };
  const next = () => {
    if (at + 1 < CALLS.length) {
      setPhase(still ? 'ask' : 'watch');
      setAt(at + 1);
    } else setAt(CALLS.length);
  };
  const again = () => {
    setChoices([]);
    setAt(0);
    setPhase(still ? 'ask' : 'watch');
  };
  const landed = useCallback(() => setPhase('told'), []);
  // The keyboard goes where the next thing to press is.
  const bar = useRef<HTMLDivElement>(null);
  const moved = useRef(false);
  useEffect(() => {
    if (moved.current && (phase === 'told' || over)) bar.current?.focus({ preventScroll: true });
    if (phase === 'fly') moved.current = true;
  }, [phase, over]);

  const in3d = phase === 'fly' || phase === 'told';
  const told = call !== null && phase === 'told' && choice !== null ? said(call, choice) : null;
  const clear = CALLS.map((_, i) => i).filter((i) => i !== 2);
  const agreed = choices.filter((c, i) => clear.includes(i) && c === (CALLS[i] === 'shot' ? 'up' : 'down')).length;
  return (
    <section className="game" aria-label="Three passes to judge">
      <div className="game__ask">
        <h1>You have the flag</h1>
        <p>{over ? 'That was the app’s own 3D. It makes one from any broadcast clip.' : 'Each pass stops as the ball is played. Was the marked player offside?'}</p>
        <ol aria-label="Your calls">{CALLS.map((c, i) => <li key={c} data-now={(i === at && choices[i] === undefined) || undefined}>{choices[i] ? <Flag way={choices[i]} small /> : i + 1}</li>)}</ol>
      </div>
      <div className="game__stage" ref={stage}>
        {call !== null && in3d ? (
          <Viewer
            call={call} teams={teams} view={view} turn={turn} attacker={call.attackers[0].key} display={{ lineColour: '#ffd21f' }}
            flight={phase === 'fly' ? { kind: 'offside', going: true, from: () => rect, onReady: () => setWorn(true), onEnd: landed } : null}
          />
        ) : null}
        {rect !== null && !(in3d && worn) && phase !== 'told' ? (
          <div className="game__frame" style={{ left: rect.x, top: rect.y, width: rect.width, height: rect.height }}>
            {phase === 'watch' ? (
              <video key={id} ref={video} src={leadOf(id)} muted playsInline autoPlay onEnded={() => setPhase('ask')} onError={() => setPhase('ask')} aria-label="The two seconds before the pass" />
            ) : <img src={frameOf(id)} alt="The moment the ball is played" />}
            {phase === 'ask' && call !== null ? <Ring call={call} /> : null}
          </div>
        ) : null}
        {phase === 'ask' && !still ? <button type="button" className="chip" onClick={play}>Watch it again</button> : null}
        {phase === 'fly' ? <button type="button" className="chip" onClick={landed}>Skip</button> : null}
        {over ? <button type="button" className="chip game__again" onClick={again}>Judge them again</button> : null}
        {phase === 'told' ? (
          <div className="chips" role="group" aria-label="View">
            {VIEWS.map((v) => <button key={v.id} type="button" className="chip" aria-pressed={v.id === view} onClick={() => { setView(v.id); setTurn((n) => n + 1); }}>{v.name}</button>)}
          </div>
        ) : null}
      </div>
      <div className="game__bar" ref={bar} tabIndex={-1}>
        {over ? (
          <>
            <div className="half half--yellow">
              <p><strong>{agreed === 2 ? 'You matched the app on both clear calls.' : agreed === 1 ? 'You matched the app on one of the two clear calls.' : 'The app saw both clear calls the other way.'}</strong> Now bring one of your own.</p>
              <WebLink className="button">Use the website</WebLink>
            </div>
            <div className="half half--red">
              <p><strong>Got a whole match?</strong> The Windows app opens videos of any length.</p>
              <DownloadLink className="button">Download for Windows</DownloadLink>
            </div>
          </>
        ) : told !== null ? (
          <div className="told" data-same={told.same ?? undefined}>
            <Flag way={choice!} />
            <div role="status"><h2>{told.head}</h2><p>{told.text}</p></div>
            <button type="button" className="button" onClick={next}>{at + 1 < CALLS.length ? 'Next pass' : 'Finish'}</button>
          </div>
        ) : phase === 'fly' ? (
          <div className="told"><Flag way={choice!} /><div role="status"><h2>{choice === 'up' ? 'Flag up' : 'Flag down'}</h2><p>Every player in the picture has been rebuilt in 3D. Going in for a look.</p></div></div>
        ) : (
          <>
            <button type="button" className="half half--yellow" disabled={phase !== 'ask'} onClick={() => decide('down')}><Flag way="down" /><span><b>Keep it down</b>Onside</span></button>
            <button type="button" className="half half--red" disabled={phase !== 'ask'} onClick={() => decide('up')}><Flag way="up" /><span><b>Flag up</b>Offside</span></button>
          </>
        )}
      </div>
    </section>
  );
}

mount(
  <>
    <header className="top">
      <a className="top__name" href="#start">{APP}</a>
      <div className="buttons"><WebLink className="button">Use the website</WebLink><DownloadLink className="button button--plain">Download for Windows</DownloadLink></div>
    </header>
    <main id="start">
      <Game />
      <section className="day">
        <h2>The assistant gets one look. You get all day.</h2>
        <div className="day__words">
          <p>{APP} takes an ordinary match video, stops it where the ball is played, and rebuilds that moment in 3D. You can stand on the line, look down from above, and read how far every attacker was from it.</p>
          <p>It works by itself through six steps and shows you each one. If it has a player on the wrong team, or a line in the wrong place, you put it right.</p>
          <p>It is free, and there is no account to make.</p>
        </div>
        <img src={appShot('offside')} alt="The app: the footage with the offside line, the same moment in 3D, and an attacker 112 cm beyond the line" loading="lazy" />
      </section>
      <section className="quarters" aria-label="Get it">
        <article className="half--yellow">
          <h2>On the website</h2>
          <p>Nothing to install. Upload a clip of up to {WEBSITE.clip} and {WEBSITE.size}, {WEBSITE.perDay}. Your calls are saved in your browser.</p>
          <WebLink className="button">Use the website</WebLink>
        </article>
        <article className="half--red">
          <h2>On your computer</h2>
          <p>Whole matches and as many calls as you like. Your videos stay with you. Fastest with an NVIDIA or Intel graphics card.</p>
          <DownloadLink className="button">Download for Windows</DownloadLink>
        </article>
        <article className="half--red"><h3>{QUESTIONS[2][0]}</h3><p>{QUESTIONS[2][1]}</p></article>
        <article className="half--yellow"><h3>{QUESTIONS[1][0]}</h3><p>{QUESTIONS[1][1]}</p></article>
      </section>
    </main>
    <footer><span>{APP}</span><span>Open source, {LICENCE}</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
