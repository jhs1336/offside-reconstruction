/** The 3D fills the first screen, and the call is worked out on the pitch itself: who sets the line, and which part of the player counts. */
import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { distance, plusMinus, sideOf, VERDICT } from '../../src/app/format';
import { badgeOf } from '../../src/app/people';
import type { View } from '../../src/app/incident/views';
import type { WorldLook } from '../../src/app/incident/World';
import { useCall, useKits, type Call } from '../_shared/landing/calls';
import { APP, LICENCE, QUESTIONS } from '../_shared/landing/facts';
import { Frame } from '../_shared/landing/Frame';
import { DownloadLink, SourceLink, WebLink } from '../_shared/landing/Links';
import { Compare, Range, Shot } from '../_shared/landing/parts';
import { Viewer } from '../_shared/landing/Viewer';
import { mount } from '../_shared/mount';
import './style.css';

/** A clear evening: a little bluer and greener than the app's own. */
const EVENING: WorldLook = { sky: '#0f1c26', grass: '#3d6f49', plain: '#35383e' };
const VIEWS: readonly { readonly id: View; readonly name: string }[] = [
  { id: 'behind', name: 'Pitchside' }, { id: 'line', name: 'Along the line' }, { id: 'side', name: 'Side on' }, { id: 'top', name: 'Above' },
];

const Buttons = () => (
  <div className="buttons">
    <WebLink className="button button--main">Use the website</WebLink>
    <DownloadLink className="button">Download for Windows</DownloadLink>
  </div>
);

/** Room beside the 3D for what is written over it. */
function useWide() {
  const [wide, setWide] = useState(() => window.matchMedia('(min-width: 981px)').matches);
  useEffect(() => {
    const m = window.matchMedia('(min-width: 981px)');
    const changed = () => setWide(m.matches);
    m.addEventListener('change', changed);
    return () => m.removeEventListener('change', changed);
  }, []);
  return wide;
}

/** The defending side, nearest their own goal first. */
const defendersOf = ({ scene }: Call) => {
  const { attack, people } = scene.selection;
  const toGoal = (key: string) => {
    const x = scene.world.objects.find((o) => o.key === key)!.position_m[0];
    return attack.direction === 'left' ? x : scene.world.dimensions.length - x;
  };
  return people.filter((p) => p.class_name !== 'referee' && p.team !== attack.team).sort((a, b) => toGoal(a.key) - toGoal(b.key));
};

type Part = 'left foot' | 'head' | 'hand';
const PARTS: readonly { readonly id: Part; readonly name: string }[] = [{ id: 'head', name: 'The head' }, { id: 'hand', name: 'A hand' }, { id: 'left foot', name: 'The left foot' }];
type Phase = 'start' | 'line' | 'part' | 'answer';
const VIEW_OF: Readonly<Record<Phase, View>> = { start: 'behind', line: 'top', part: 'side', answer: 'behind' };
const SHIFTED = [-0.17, 0] as const;
const CENTRED = [0, 0] as const;

function Call3d() {
  const call = useCall('beyond');
  const teams = useKits(call);
  const wide = useWide();
  const [phase, setPhase] = useState<Phase>('start');
  const [view, setView] = useState<View>('behind');
  const [turn, setTurn] = useState(0);
  /** The defender or the part tried last. */
  const [tried, setTried] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [video, setVideo] = useState(false);
  const defenders = useMemo(() => (call === null ? [] : defendersOf(call)), [call]);
  const a = call?.attackers[0] ?? null;
  const nameOf = (key: string) => {
    const badge = badgeOf(call!.scene.selection.people.find((p) => p.key === key)!);
    return badge === 'GK' ? 'The goalkeeper' : `Number ${badge}`;
  };
  const go = (to: Phase) => {
    setPhase(to);
    setView(VIEW_OF[to]);
    setTurn((t) => t + 1);
    setTried(null);
    setVideo(false);
  };
  const tryDefender = (key: string) => {
    if (call === null || phase !== 'line') return;
    if (key === call.scene.offside!.result!.line!.key) go('part');
    else setTried(key);
  };

  // The next question is read out, and stays under the keyboard.
  const card = useRef<HTMLDivElement>(null);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) first.current = false;
    else card.current?.focus({ preventScroll: true });
  }, [phase]);

  const rank = defenders.findIndex((p) => p.key === tried);
  const wrongDefender = phase !== 'line' || tried === null ? null
    : rank === 0 ? 'The goalkeeper is the last one. You want the next.'
      : rank > 0 ? `${nameOf(tried)} has ${rank} others nearer the goal. Look for the one with only the goalkeeper behind.`
        : `${nameOf(tried)} is attacking. The line is set by the blue side.`;
  const part = a?.parts.find((p) => p.point.part === tried);
  const wrongPart = tried === 'hand' ? 'Hands and arms never count, as a player cannot score with them.' : part ? `The head is ${distance(part.margin_m)} beyond the line, but another part is further.` : null;
  return (
    <section className="stage" data-phase={phase} aria-label="Was number 11 offside?">
      <div className="stage__3d">
        <Viewer
          call={call} teams={teams} look={EVENING} view={view} turn={turn} shift={wide ? SHIFTED : CENTRED}
          line={phase === 'part' || phase === 'answer'} attacker={phase === 'part' || phase === 'answer' ? (a?.key ?? null) : null}
          current={phase === 'line' ? tried : (a?.key ?? null)} hover={phase === 'line' ? hover : null} display={{ distance: phase === 'answer' }}
          onPick={tryDefender} onHover={setHover}
        />
        {video && call !== null ? <div className="stage__video"><Frame call={call} teams={teams} fit="meet" plane people="teams" attacker={a?.key} /></div> : null}
        {phase === 'answer' ? (
          <div className="views" role="group" aria-label="View">
            {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={!video && v.id === view} onClick={() => { setVideo(false); setView(v.id); setTurn((t) => t + 1); }}>{v.name}</button>)}
            <button type="button" aria-pressed={video} onClick={() => setVideo(true)}>On the video</button>
          </div>
        ) : null}
      </div>
      <div className="stage__over">
        {phase === 'start' ? (
          <div className="ask">
            <h1>Was number&nbsp;11 offside?</h1>
            <p>{APP} turns one video of a match into a 3D scene and measures it. This is a real call. Work it out in two clicks, then bring your own.</p>
            <div className="buttons">
              <button type="button" className="button button--light" onClick={() => go('line')}>Work it out</button>
              <WebLink className="button button--main">Use the website</WebLink>
            </div>
            <p className="ask__small">Free, with no account. Also <DownloadLink>for Windows</DownloadLink>.</p>
          </div>
        ) : (
          <div className="card" ref={card} tabIndex={-1}>
            {phase === 'line' ? (
              <>
                <p className="card__at">Question 1 of 2</p>
                <h2>Who sets the line?</h2>
                <p>An attacker is offside when they are nearer the goal than both the ball and the second-last defender. The goalkeeper counts as one. Click the second-last defender on the pitch, or here.</p>
                <div className="choices choices--row">
                  {defenders.slice(0, 4).toSorted((p, q) => badgeOf(p).localeCompare(badgeOf(q))).map((p) => (
                    <button key={p.key} type="button" data-wrong={p.key === tried || undefined} aria-label={nameOf(p.key)} onClick={() => tryDefender(p.key)} onPointerEnter={() => setHover(p.key)} onPointerLeave={() => setHover(null)}>{badgeOf(p)}</button>
                  ))}
                </div>
                <p className="card__said" role="status">{wrongDefender}</p>
              </>
            ) : null}
            {phase === 'part' ? (
              <>
                <p className="card__at">Question 2 of 2</p>
                <h2>Which part of number 11 counts?</h2>
                <p>Number 7 it was, and the line now stands at their foot. Here it is from the side, with the goal to the left.</p>
                <div className="choices">
                  {PARTS.map((p) => <button key={p.id} type="button" data-wrong={p.id === tried || undefined} onClick={() => { if (p.id === a?.leading.point.part) go('answer'); else setTried(p.id); }}>{p.name}</button>)}
                </div>
                <p className="card__said" role="status">{wrongPart}</p>
              </>
            ) : null}
            {phase === 'answer' && a !== null ? (
              <>
                <h2 className="card__verdict">{VERDICT[a.classification]}</h2>
                <p className="card__margin"><strong>{distance(a.margin_m)}</strong> {sideOf(a.margin_m)}</p>
                <Range m={a.margin_m} range={a.uncertainty.range_m} />
                <p>Measured at the {a.leading.point.part}. It could be off by {plusMinus(a.uncertainty.range_m)}, which does not change the answer.</p>
                <div className="card__next">
                  <h3>Now try your own clip</h3>
                  <Buttons />
                </div>
              </>
            ) : null}
            <button type="button" className="quiet" onClick={() => go(phase === 'answer' ? 'start' : 'answer')}>{phase === 'answer' ? 'Start again' : 'Just show me'}</button>
          </div>
        )}
      </div>
    </section>
  );
}

/** The same moment twice, one over the other: the video up to the bar, the 3D after it. */
function Compared() {
  const call = useCall('beyond');
  const teams = useKits(call);
  const [at, setAt] = useState(50);
  return (
    <div className="compared" style={{ '--at': `${at}%` } as CSSProperties}>
      <Viewer call={call} teams={teams} look={EVENING} view="camera" attacker={call?.attackers[0].key ?? null} />
      <div className="compared__video">{call !== null ? <Frame call={call} fit="meet" /> : null}</div>
      <i className="compared__bar" />
      <span>Video</span><span>3D</span>
      <input type="range" min="0" max="100" value={at} aria-label="How much of the video to show over the 3D" onChange={(e) => setAt(Number(e.target.value))} />
    </div>
  );
}

const STEPS: readonly (readonly [string, string])[] = [
  ['Stop at the pass', 'Open a video and pick the frame. The app finds the touches of the ball and offers them.'],
  ['Check what it found', 'The pitch, the players, the ball and the teams. Drag, swap or add whatever is wrong.'],
  ['Read the distance', 'Every attacker, measured to the line, with how far that could be off.'],
];
const ROWS: readonly { readonly shot: string; readonly crop: readonly [number, number, number, number]; readonly alt: string; readonly name: string; readonly text: string }[] = [
  { shot: 'offside', crop: [1920, 86, 480, 366], alt: 'Player 11: offside position, 112 cm beyond the line, plus or minus 47 cm, chance of being offside over 99%', name: 'It says how sure it is', text: 'Every distance comes with a ±. When the gap is smaller than that, the answer is “too close to tell”, and the app does not pick a side.' },
  { shot: 'pitch', crop: [700, 520, 1000, 688], alt: 'Blue lines drawn over the painted penalty area, with rings to drag', name: 'You can correct every step', text: 'Drag a pitch line, change a team, add a defender it missed. Only what depends on it is worked out again, and you can go back to an earlier answer.' },
  { shot: 'matchday', crop: [540, 380, 1090, 750], alt: 'The Matchday view of the call', name: 'You get something to show', text: 'Open the result on a full screen, save the 3D as a picture, or keep a one-page PDF with the footage, the line and your conclusion.' },
];

mount(
  <>
    <header className="top">
      <a className="top__name" href="#start">{APP}</a>
      <nav aria-label="Page"><a href="#how">How it works</a><a href="#features">Features</a><a href="#compare">Website or download</a><a href="#questions">Questions</a></nav>
      <Buttons />
    </header>
    <main id="start">
      <Call3d />
      <section className="how" id="how">
        <div className="how__head">
          <h2>How it works</h2>
          <p>One ordinary camera is enough. The lines on the pitch tell the app where it stood, and every player is rebuilt as a body where they were. Slide to compare the two.</p>
        </div>
        <Compared />
        <ol>{STEPS.map(([name, text], i) => <li key={name}><h3><b>{i + 1}</b>{name}</h3><p>{text}</p></li>)}</ol>
      </section>
      <section className="features" id="features">
        <h2>Features</h2>
        {ROWS.map((r) => <article key={r.shot}><Shot name={r.shot} crop={r.crop} alt={r.alt} /><div><h3>{r.name}</h3><p>{r.text}</p></div></article>)}
      </section>
      <section className="compare" id="compare">
        <h2>Website or download?</h2>
        <p>The same app, free both ways. Start with the website, and take the download when you want whole matches.</p>
        <Compare />
      </section>
      <section className="questions" id="questions">
        <h2>Common questions</h2>
        <div>{QUESTIONS.map(([q, a]) => <details key={q}><summary>{q}</summary><p>{a}</p></details>)}</div>
      </section>
      <section className="last">
        <h2>Got a call you still argue about?</h2>
        <Buttons />
      </section>
    </main>
    <footer><span>{APP}</span><span>Free and open source ({LICENCE})</span><SourceLink>Source code</SourceLink></footer>
  </>,
  { long: true },
);
