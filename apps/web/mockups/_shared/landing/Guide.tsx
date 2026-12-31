/**
 * The window of the third round: one real call worked through in four steps,
 * numbered across its top, which is then the app's own viewer. On the footage
 * a bar can be pulled across to the 3D underneath, seen from the same camera:
 * the lens's bend is taken out of the frame (`straight.ts`), and the line, the
 * distance and the numbers are drawn once, over both.
 * Two pages use it, each in its own colours (guide.css says which it needs).
 */
import { useEffect, useImperativeHandle, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type Ref } from 'react';
import { distance, plusMinus, sideOf, signed, VERDICT } from '../../../src/app/format';
import { badgeOf, paintOf, type Teams } from '../../../src/app/people';
import { VIEWS, type View } from '../../../src/app/incident/views';
import { Icon } from '../../../src/app/ui/Icon';
import { ball, frames, frameUrl } from '../data';
import { useBodies, useCall, useKits, type Call, type CallId } from './calls';
import { HOW } from './facts';
import { Frame } from './Frame';
import { DownloadLink, WebLink } from './Links';
import { CHOSEN_FRAME, FIRST, isPass, offBy, Scrub } from './moment';
import { Range } from './parts';
import { useStraight } from './straight';
import { Viewer } from './Viewer';
import './guide.css';

const CALLS: readonly { readonly id: CallId; readonly name: string }[] = [
  { id: 'beyond', name: 'Beyond the line' },
  { id: 'behind', name: 'Behind the line' },
  { id: 'close', name: 'Too close' },
];
const WHO = ['Making the run', 'Wide, at the bottom left', 'Behind the passer'];

/** What the window shows once the steps are done. */
export interface Look {
  readonly id: CallId;
  readonly view: View;
  readonly shown: '3d' | 'footage';
  /** On the footage: the bar to the 3D is out. */
  readonly slide: boolean;
}
const START: Look = { id: 'beyond', view: 'behind', shown: '3d', slide: false };
/** How much of the picture is footage, in percent, with the bar put away and as it comes out. */
const AWAY = 100;
const HALF = 50;
/** The 3D needs this long (ms) to get to the camera's place: the bar comes out after it. */
const GLIDE = 750;
/** Beside the footage the 3D has nothing of its own written in it. */
const BARE = { plane: false, distance: false, numbers: false };
/** How wide the picture is, for writing that has to stay readable on a small one. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(900);
  useEffect(() => {
    const seen = new ResizeObserver(([e]) => setWidth(Math.max(1, Math.round(e.contentRect.width))));
    seen.observe(ref.current!);
    return () => seen.disconnect();
  }, []);
  return [ref, width] as const;
}

export interface GuideHandle {
  /** Leaves the steps out and shows this, with the window in sight. */
  readonly open: (to: Partial<Look>) => void;
}
interface Props {
  /** The magnifying glass opens a close-up in the corner, or takes the whole picture closer. */
  readonly zoom: 'corner' | 'whole';
  /** The bar between footage and 3D comes with a switch, or waits at the picture's edge. */
  readonly bar: 'switch' | 'edge';
  readonly ref?: Ref<GuideHandle>;
}

/** One frame of the clip. The passer's boot is shown larger only when asked for. */
function Moment({ frame, zoom }: { readonly frame: number; readonly zoom: Props['zoom'] }) {
  const [near, setNear] = useState(false);
  const [x, y] = ball.image;
  const what = `Frame ${frame - FIRST + 1} of ${frames.length}`;
  return (
    <div className="guide__moment" data-near={(near && zoom === 'whole') || undefined} style={{ '--x': `${(x / 1280) * 100}%`, '--y': `${(y / 720) * 100}%` } as CSSProperties}>
      <img src={frameUrl(frame)} alt={what} />
      {near && zoom === 'corner' ? (
        <div className="guide__close-up">
          <svg viewBox={`${x - 84} ${y - 72} 164 123`} role="img" aria-label="The ball and the passer’s boot, closer"><image href={frameUrl(frame)} width="1280" height="720" /></svg>
        </div>
      ) : null}
      <button type="button" className="guide__zoom" aria-pressed={near} onClick={() => setNear(!near)}>
        <Icon name={near ? 'close' : 'search'} />{near ? 'Zoom out' : 'Zoom in'}
      </button>
    </div>
  );
}

/** The pass can be found by hand, or by the app: the frames then run to it. */
function FindPass({ frame, onFrame, onDone }: { readonly frame: number; readonly onFrame: (n: number) => void; readonly onDone: () => void }) {
  /** The frame that was tried last, right or not. */
  const [tried, setTried] = useState<number | null>(null);
  const [auto, setAuto] = useState<'no' | 'looking' | 'found'>('no');
  useEffect(() => {
    if (auto !== 'looking') return;
    const next = frame + Math.sign(CHOSEN_FRAME - frame);
    const timer = setTimeout(() => {
      onFrame(next);
      if (next === CHOSEN_FRAME) setAuto('found');
    }, 85);
    return () => clearTimeout(timer);
  }, [auto, frame, onFrame]);
  const find = () => {
    setTried(null);
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) return setAuto('looking');
    onFrame(CHOSEN_FRAME);
    setAuto('found');
  };
  const off = offBy(frame);
  const wrong = tried === frame && !isPass(frame);
  const found = auto === 'found' && off === 0;
  return (
    <>
      <h2>Stop where the boot meets the ball</h2>
      <p>Offside is judged at the moment a teammate plays the ball. Here it goes to the gold player on the edge of the box.</p>
      <Scrub frame={frame} onFrame={(n) => { setAuto('no'); onFrame(n); }} />
      <p className="guide__said" data-right={found || undefined} role="status">
        {found ? 'Found it: the boot is on the ball.' : wrong ? `${Math.abs(off)} ${Math.abs(off) === 1 ? 'frame' : 'frames'} ${off < 0 ? 'early' : 'late'}. A sprinting player covers about 30 cm in each one.` : null}
      </p>
      {found || wrong ? null : <button type="button" className="guide__auto" disabled={auto === 'looking'} onClick={find}><Icon name="search" />Or find the pass automatically</button>}
      {wrong
        ? <button type="button" className="button button--main" onClick={onDone}>Go to the right frame</button>
        : <button type="button" className="button button--main" disabled={auto === 'looking'} onClick={() => { if (isPass(frame)) onDone(); else setTried(frame); }}>Use this frame</button>}
    </>
  );
}

function Task({ step, frame, call, picked, onFrame, onPick, onStep }: {
  readonly step: number;
  readonly frame: number;
  readonly call: Call | null;
  readonly picked: string | null;
  readonly onFrame: (n: number) => void;
  readonly onPick: (key: string) => void;
  readonly onStep: (n: number) => void;
}) {
  if (step === 0) return <FindPass frame={frame} onFrame={onFrame} onDone={() => onStep(1)} />;
  if (step === 1) {
    return (
      <>
        <h2>The app has found the pitch</h2>
        <p>Its blue lines lie on the painted ones. That tells it where the camera stood, and where every metre of grass is.</p>
        <button type="button" className="button button--main" onClick={() => onStep(2)}>The lines fit</button>
      </>
    );
  }
  if (step === 2) {
    return (
      <>
        <h2>Who do you want to check?</h2>
        <p>Gold attacks the goal on the left. Click a gold player in the picture, or here.</p>
        <div className="guide__who" role="group" aria-label="Attackers">
          {call?.attackers.map((a, i) => (
            <button key={a.key} type="button" aria-pressed={a.key === picked} onClick={() => onPick(a.key)}>
              <b>{badgeOf(call.scene.selection.people.find((p) => p.key === a.key)!)}</b>{WHO[i]}
            </button>
          ))}
        </div>
        <button type="button" className="button button--main" disabled={picked === null} onClick={() => onStep(3)}>View in 3D</button>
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
    <div className="guide__answer">
      <div aria-live="polite">
        <p className="guide__verdict" data-verdict={a.classification}>{VERDICT[a.classification]}</p>
        <p className="guide__margin"><strong>{distance(a.margin_m)}</strong> {sideOf(a.margin_m)}</p>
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
      <div className="guide__next">
        <h2>Now try your own clip</h2>
        <WebLink className="button button--main">Use the website</WebLink>
        <DownloadLink className="button">Download for Windows</DownloadLink>
      </div>
    </div>
  );
}

/** The bar itself. Out, it follows a press anywhere on the picture; put away, only its tab at the edge can be taken. */
function Bar({ at, onAt, onHeld, edge }: { readonly at: number; readonly onAt: (at: number) => void; readonly onHeld: (held: boolean) => void; readonly edge: boolean }) {
  const held = useRef(false);
  const away = at >= AWAY;
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const { left, width } = e.currentTarget.parentElement!.getBoundingClientRect();
    onAt(Math.min(edge ? 99 : AWAY - 2, Math.max(2, ((e.clientX - left) / width) * 100)));
  };
  const letGo = () => {
    if (!held.current) return;
    held.current = false;
    onHeld(false);
    // Left at the edge, it goes back to where it waits.
    if (edge && at > 95) onAt(AWAY);
  };
  const onKey = (e: KeyboardEvent) => {
    const by = ({ ArrowLeft: -4, ArrowDown: -4, ArrowRight: 4, ArrowUp: 4, PageDown: -20, PageUp: 20, Home: -100, End: 100 } as Readonly<Record<string, number>>)[e.key];
    if (by === undefined) return;
    e.preventDefault();
    onAt(Math.min(edge ? AWAY : AWAY - 2, Math.max(2, at + by)));
  };
  return (
    <div
      className="guide__slide" data-away={away || undefined}
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); held.current = true; onHeld(true); if (!away) move(e); }}
      onPointerMove={(e) => { if (held.current) move(e); }} onPointerUp={letGo} onPointerCancel={letGo}
      onClick={() => { if (away) onAt(HALF); }}
    >
      <i className="guide__bar" />
      <span className="guide__grip" role="slider" tabIndex={0} aria-label="How much is footage, and how much 3D" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(at)} aria-valuetext={`${Math.round(at)}% footage`} onKeyDown={onKey}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6" /></svg>
        {away ? <b>3D</b> : null}
      </span>
      {away ? null : <><span className="guide__side">Footage</span><span className="guide__side">3D</span></>}
    </div>
  );
}

export function Guide({ zoom, bar, ref }: Props) {
  const [step, setStep] = useState(0);
  const [frame, setFrame] = useState(FIRST + 1);
  const [picked, setPicked] = useState<string | null>(null);
  /** The steps are done, or were left out: the window is the viewer now. */
  const [free, setFree] = useState(false);
  /** They were worked through, not left out. */
  const [done, setDone] = useState(false);
  const [look, setLook] = useState(START);
  const [turn, setTurn] = useState(0);
  const [at, setAt] = useState(AWAY);
  const [held, setHeld] = useState(false);
  /** The bar has been moved: it need not show itself any more. */
  const [moved, setMoved] = useState(false);
  const [hover, setHover] = useState<string | null>(null);
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const call = useCall(look.id);
  const teams = useKits(call);
  const straight = useStraight(look.id, free);
  // Fetched while the first steps are done, so that the last one starts at once.
  useBodies('beyond');
  const root = useRef<HTMLElement>(null);
  const panel = useRef<HTMLElement>(null);
  const [picture, width] = useWidth();
  const out = useRef(0);
  useEffect(() => () => clearTimeout(out.current), []);
  /** Brings the bar out, or puts it away. */
  const bring = (to: Look, wait: boolean) => {
    clearTimeout(out.current);
    const slides = to.shown === 'footage' && to.slide;
    setAt(slides && !wait ? HALF : AWAY);
    if (slides && wait) out.current = window.setTimeout(() => setAt(HALF), GLIDE);
  };

  const land = () => { setFree(true); setDone(true); };
  const goTo = (n: number) => {
    setStep(n);
    if (n > 0) setFrame(CHOSEN_FRAME);
    if (n === 3 && still) land();
  };
  const show = (to: Partial<Look>) => {
    const next = { ...look, ...to };
    setLook(next);
    setTurn((t) => t + 1);
    bring(next, look.shown === '3d' && !still);
  };
  useImperativeHandle(ref, () => ({
    open: (to) => {
      setFree(true);
      setStep(3);
      setPicked(null);
      const next = { ...START, ...to };
      setLook(next);
      setTurn((t) => t + 1);
      bring(next, !still);
      root.current?.scrollIntoView({ block: 'start' });
    },
  }), [still]);
  const skip = () => { setFree(true); setStep(3); };
  const restart = () => {
    setFree(false);
    setDone(false);
    setStep(0);
    setFrame(FIRST + 1);
    setPicked(null);
    setLook(START);
    bring(START, false);
  };
  // What to do next is read out, and stays under the keyboard, when the step changes.
  const was = useRef(step);
  useEffect(() => {
    if (was.current === step) return;
    was.current = step;
    panel.current?.focus({ preventScroll: true });
  }, [step]);

  const flying = step === 3 && !free;
  const attacker = call?.attackers.find((m) => m.key === picked)?.key ?? call?.attackers[0].key ?? null;
  const pick = (key: string) => { if (call?.attackers.some((m) => m.key === key)) setPicked(key); };
  const footage = free && look.shown === 'footage';
  /** The bar is there. The 3D under the footage stands where the footage was filmed from, so that it can be brought out at once. */
  const under = footage && (bar === 'edge' || look.slide);
  /** The frame without the lens's bend, as the 3D beside it is drawn. */
  const seen = straight ?? call;
  const slideTo = (to: number) => {
    clearTimeout(out.current);
    setAt(to);
    setMoved(true);
    if (bar === 'edge') setLook({ ...look, slide: to < AWAY });
  };
  return (
    <section ref={root} aria-label="Try one call">
      <div className="guide">
        <header className="guide__top">
          {free ? (
            <div className="guide__tools">
              <div className="segments" role="group" aria-label="Call">
                {CALLS.map((c) => <button key={c.id} type="button" aria-pressed={c.id === look.id} onClick={() => { setLook({ ...look, id: c.id }); setPicked(null); }}>{c.name}</button>)}
              </div>
              <button type="button" className="guide__quiet" onClick={restart}>{done ? 'Do the steps again' : 'Do the 4 steps'}</button>
              <div className="segments" role="group" aria-label="Picture">
                <button type="button" aria-pressed={footage} onClick={() => { if (!footage) show({ shown: 'footage' }); }}>Footage</button>
                <button type="button" aria-pressed={!footage} onClick={() => { if (footage) show({ shown: '3d' }); }}>3D</button>
              </div>
            </div>
          ) : (
            <ol className="guide__steps">
              {HOW.map(([name], i) => (
                <li key={name}>
                  <button type="button" aria-current={i === step ? 'step' : undefined} data-done={i < step || undefined} disabled={i > step} onClick={() => { if (i < step) goTo(i); }}>
                    <b>{i < step ? <Icon name="check" /> : i + 1}</b><span>{name}</span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </header>
        <div ref={picture} className="guide__picture" data-footage={footage || undefined} data-held={held || undefined} data-peek={(under && bar === 'edge' && !moved && !look.slide) || undefined} style={{ '--at': at } as CSSProperties}>
          {step === 0 ? <Moment frame={frame} zoom={zoom} /> : null}
          {step === 1 && call !== null ? <Frame call={call} fit="meet" lines lineColour="#4db1ff" className="guide__found" label="The frame, with the pitch’s lines drawn over it" /> : null}
          {step === 2 && call !== null ? <Frame call={call} teams={teams} fit="meet" people="teams" attacker={picked} onPick={pick} /> : null}
          {step === 3 ? (
            <Viewer
              call={footage ? seen : call} teams={teams} view={footage ? 'camera' : look.view} turn={turn} hover={hover} onPick={pick} onHover={setHover}
              attacker={footage ? null : attacker} line={!footage} display={footage ? BARE : undefined}
              flight={flying ? { kind: 'offside', going: true, onEnd: land } : null}
            />
          ) : null}
          {free && seen !== null ? (
            <div hidden={!footage}>
              <img className="guide__footage" src={seen.frame} alt="The frame from the video" />
              <div className="guide__marks">
                <Frame call={seen} teams={teams} fit="meet" image={false} px={1280 * Math.max(1 / 900, 0.72 / width)} plane people="teams" attacker={attacker} onPick={pick} label="The offside line, the distance to it and everyone’s number" />
              </div>
            </div>
          ) : null}
          {under ? <Bar at={at} onAt={slideTo} onHeld={setHeld} edge={bar === 'edge'} /> : null}
          {free && !footage ? (
            <div className="guide__views segments" role="group" aria-label="View">
              {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === look.view} onClick={() => show({ view: v.id })}>{v.name}</button>)}
            </div>
          ) : null}
          {footage && bar === 'switch' ? (
            <button type="button" className="guide__switch" role="switch" aria-checked={look.slide} onClick={() => show({ slide: !look.slide })}><i />Compare with the 3D</button>
          ) : null}
        </div>
        <aside className="guide__panel" ref={panel} tabIndex={-1}>
          {free
            ? (call !== null && teams !== null ? <Answer call={call} teams={teams} picked={attacker} onPick={setPicked} /> : null)
            : (
              <div className="guide__task">
                <Task step={step} frame={frame} call={call} picked={picked} onFrame={setFrame} onPick={setPicked} onStep={goTo} />
                <button type="button" className="guide__quiet guide__skip" onClick={skip}>{flying ? 'Skip the flight' : 'Skip to the 3D'}</button>
              </div>
            )}
        </aside>
      </div>
      <p className="guide__note">
        {!free ? 'A real call, with the numbers the app gave.'
          : footage ? (under ? 'Slide between the video and the 3D made from it, both from the same camera.' : 'The line and the distance, drawn on the video itself.')
            : 'This is the app’s own viewer. Drag to look round, and double-click a player to go closer.'}
      </p>
    </section>
  );
}
