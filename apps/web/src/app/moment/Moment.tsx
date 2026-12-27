/** The Moment step: the passes found, the frame large, and the frames round it. */
import { useState, type ReactNode } from 'react';
import { actionLabel, isActive, PART_LABEL, refinedFrame, visibleTouches, type PassPerson, type PassRecord, type TouchRecord } from '../../passes/pass-scan-api';
import { frameImageUrl, frameThumbnailUrl } from '../../video/api';
import { DevSlot } from '../dev/slots';
import { clock, duration, plural } from '../format';
import { Picture, CloseUp } from '../incident/Picture';
import { lookOf } from '../people';
import { Button, Facts, IconButton, Section, Select, Working } from '../ui/controls';
import { Icon } from '../ui/Icon';
import type { Moment } from './use-moment';

/** Seconds a scan takes for each frame, roughly. */
const SCAN_S = 0.3;
const RANGES = [5, 15] as const;

function touchWords(t: TouchRecord): string {
  const what = t.action ? actionLabel(t.action) : t.kind === 'pass' ? 'Pass' : 'Touch';
  return t.part !== null ? `${what}, ${PART_LABEL[t.part] ?? t.part}` : what;
}

const CAME: Readonly<Record<PassRecord['outcome'], string>> = { received: 'to a teammate', opponent: 'an opponent got it', unseen: 'not seen to arrive' };
const Shirt = ({ of }: { readonly of: PassPerson }) => (of.colour === null ? null : <i className="swatch" style={{ background: lookOf(of.colour)?.fill }} />);

/** On the left: finding the passes, and those found. */
export function MomentList({ moment: m }: { readonly moment: Moment }) {
  const [range, setRange] = useState<string>(String(RANGES[0]));
  const [unlikely, setUnlikely] = useState(false);
  const { scans } = m;
  if (m.timeline === null) return <Section title="Passes"><p className="note">Opening the video.</p></Section>;
  const pts = m.timeline.pts;
  const frames = (seconds: number) => Math.round(seconds / m.frameSeconds);
  const spanOf = (r: string): [number, number] =>
    r === 'all' ? [0, m.count - 1] : [Math.max(0, m.frame - frames(Number(r))), Math.min(m.count - 1, m.frame + frames(Number(r)))];
  const span = spanOf(range);
  const start = () => {
    const [first, last] = span;
    void scans.start(range === 'all' ? { players: true } : { start_pts: pts[first], end_pts: pts[last], players: true });
  };
  const status = scans.status;
  const scan = status?.scan ?? null;
  const running = scan !== null && isActive(scan.state);
  const all = visibleTouches(status?.touches ?? [], { passesOnly: false, lowConfidence: true });
  // Before the passes were told from other touches, every likely touch was one.
  const first = (t: TouchRecord) => (m.passes === null ? t.shown : m.passOf.get(t.id)?.shown === true);
  const touches = unlikely ? all : all.filter(first);
  const more = all.filter((t) => !first(t)).length;
  const form = (
    <div className="ask-scan">
      <Select label="Where to look" value={range} onChange={setRange} options={[...RANGES.map((s) => [String(s), `${s} seconds either side`] as const), ['all', 'The whole video'] as const]} />
      <Button onClick={start} disabled={scans.busy}>{scan === null ? 'Find passes' : 'Search again'}</Button>
      <p className="note">Looks {range === 'all' ? 'through all of it' : `from ${clock(m.time(span[0]), 0)} to ${clock(m.time(span[1]), 0)}`} and takes about {duration((span[1] - span[0]) * SCAN_S)}. You can go on meanwhile.</p>
    </div>
  );
  return (
    <>
      <Section title="Find passes">
        {scan === null ? <p className="note">Go to the pass yourself, or have the passes near here found for you.</p> : null}
        {running && scan !== null ? (
          <>
            <Working label={scan.state === 'stopping' ? 'Stopping' : scan.progress.share == null ? 'Getting ready' : 'Looking for passes'} usual={scan.progress.remaining_s !== null ? `${duration(scan.progress.remaining_s)} left` : undefined} value={scan.progress.share ?? undefined} max={1} />
            <Button kind="quiet" disabled={scans.busy || scan.state === 'stopping'} onClick={() => void scans.stop()}>Stop</Button>
          </>
        ) : form}
        {scans.error ? <p className="note"><em>{scans.error}</em></p> : null}
      </Section>
      {scan !== null ? (
        <Section title={scans.scans.length > 1 ? 'Passes found' : `${scan.state === 'done' ? 'Found' : 'Looking'} in ${scan.whole_video ? 'the whole video' : `${clock(scan.first_time_s ?? 0, 0)} to ${clock(scan.last_time_s ?? 0, 0)}`}`}>
          {scans.scans.length > 1 ? (
            <Select label="Which search" value={scans.selectedId ?? ''} onChange={(id) => scans.select(id)} options={scans.scans.map((s, i) => [s.id, `${s.whole_video ? 'Whole video' : `${clock(s.first_time_s ?? 0, 0)} to ${clock(s.last_time_s ?? 0, 0)}`}, ${s.shown} found${scans.scans.slice(0, i).some((n) => n.first_frame_index === s.first_frame_index && n.last_frame_index === s.last_frame_index) ? ', earlier' : ''}`] as const)} />
          ) : null}
          {!running && scan.state !== 'done' ? (
            <div className="actions">
              <p className="note">{scan.state === 'failed' ? `It did not finish: ${scan.error ?? 'unknown reason'}` : `Stopped after ${Math.round((100 * scan.progress.done_frames) / Math.max(1, scan.progress.total_frames))}%.`}</p>
              <Button disabled={scans.busy} onClick={() => void scans.resume()}>Go on</Button>
            </div>
          ) : null}
          {touches.length > 0 ? (
            <ul className="touches">
              {touches.map((t) => {
                const pass = m.passOf.get(t.id);
                return <li key={t.id}>
                  <button type="button" aria-pressed={t.id === m.chosen?.touch.id} onClick={() => m.choose(t)}>
                    <img src={frameThumbnailUrl(m.videoId!, pts[Math.min(t.frame_index, pts.length - 1)], 200)} alt="" loading="lazy" />
                    <span>
                      <b>{clock(m.time(t.frame_index))}{pass ? <Shirt of={pass.passer} /> : null}</b>
                      {pass && !t.action ? `Pass${t.part !== null ? `, ${PART_LABEL[t.part] ?? t.part}` : ''}` : touchWords(t)}
                      <small>{pass ? `${CAME[pass.outcome]}, ` : ''}{Math.round((pass ?? t).confidence * 100)}% sure</small>
                    </span>
                  </button>
                </li>;
              })}
            </ul>
          ) : scan.state === 'done' ? <p className="note">No pass was found there.</p> : null}
          {more > 0 ? <Button kind="quiet" onClick={() => setUnlikely(!unlikely)}>{m.passes === null ? (unlikely ? 'Hide the unlikely ones' : `Show ${plural(more, 'unlikely one')}`) : unlikely ? 'Only the likely passes' : `Show ${plural(more, 'other touch', 'other touches')}`}</Button> : null}
        </Section>
      ) : null}
    </>
  );
}

/** The pass picked: the ball's way and whom it was for, on the frame it is played in and the one it arrives in. */
function passDrawing(m: Moment, u: number): ReactNode {
  const p = m.pass;
  if (p === null) return null;
  const played = m.frame === p.frame_index;
  const box = played ? p.receiver?.box : m.frame === p.receiver?.last_frame_index ? p.receiver.last_box : null;
  return (
    <g fill="none">
      {played && p.ball.length > 1 ? (
        <>
          <polyline points={p.ball.map((b) => b.at_contact.join(',')).join(' ')} stroke="#000" strokeOpacity={0.45} strokeWidth={4 * u} />
          <polyline points={p.ball.map((b) => b.at_contact.join(',')).join(' ')} stroke="#ffb224" strokeWidth={2 * u} />
        </>
      ) : null}
      {box ? (
        <>
          <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} rx={3 * u} stroke="#ffb224" strokeWidth={1.75 * u} strokeDasharray={p.outcome === 'received' ? undefined : `${5 * u} ${4 * u}`} />
          <text x={(box[0] + box[2]) / 2} y={box[1] - 6 * u} textAnchor="middle" fontSize={12 * u} fontWeight={600} fill="#ffb224" stroke="#000" strokeOpacity={0.6} strokeWidth={3 * u} paintOrder="stroke">{p.outcome === 'received' ? 'Receiver' : 'Likely receiver'}</text>
        </>
      ) : null}
    </g>
  );
}

/** What a suggested pass shows in this frame: the ball, and who touches it. */
function touchDrawing(m: Moment, u: number): ReactNode {
  const touch = m.suggested?.touch;
  if (!touch) return null;
  const f = refinedFrame(touch, m.frame);
  const ball = f?.ball ?? (m.frame === touch.frame_index ? touch.point : null);
  const box = f?.toucher_box ?? (m.frame === touch.frame_index ? touch.toucher_box : null);
  return (
    <g fill="none">
      {box ? <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} rx={3 * u} stroke="#fff" strokeOpacity={0.55} strokeWidth={1.25 * u} /> : null}
      {ball ? (
        <>
          <circle cx={ball[0]} cy={ball[1]} r={13 * u} stroke="#000" strokeOpacity={0.45} strokeWidth={3.5 * u} />
          <circle cx={ball[0]} cy={ball[1]} r={13 * u} stroke="#fff" strokeWidth={1.5 * u} strokeDasharray={f?.ball_source === 'path' ? `${3 * u} ${2.5 * u}` : undefined} />
        </>
      ) : null}
    </g>
  );
}
export function MomentPicture({ moment: m, small }: { readonly moment: Moment; readonly small?: boolean }) {
  return (
    <Picture src={m.src} width={m.width} height={m.height} small={small} label={`Frame ${m.frame} of the video`} hint={m.error}
      draw={(u) => (
        <>
          {m.playing ? null : passDrawing(m, u)}
          {m.playing ? null : touchDrawing(m, u)}
          {__DEV_TOOLS__ ? <DevSlot name="moment" moment={m} u={u} /> : null}
        </>
      )} />
  );
}

/** What came of the pass picked, and whom it was for. */
function PassDetails({ moment: m }: { readonly moment: Moment }) {
  const { pass: p, chosen } = m;
  if (p === null) return null;
  const chance = p.receiver_probability;
  const followed = p.end_frame_index > p.frame_index;
  return (
    <Section title="This pass">
      <Facts rows={[
        ['It went', CAME[p.outcome]],
        p.outcome !== 'received' && p.receiver !== null && chance !== null ? ['Likely for', `the player marked, ${Math.round(chance * 100)}%`] : null,
        followed && p.end_time_s !== null && p.time_s !== null ? ['Ball followed for', `${(p.end_time_s - p.time_s).toFixed(1)} s`] : null,
      ]} />
      {!followed ? <p className="note"><em>The ball could not be followed from here.</em> Play on to see where it goes.</p>
        : p.outcome !== 'received' && p.receiver === null ? <p className="note">Nobody in view stands out as the one it was for.</p> : null}
      {chosen?.touch.action === 'THROW IN' ? <p className="note"><em>This looks like a throw-in.</em> Nobody can be offside straight from one.</p> : null}
      {followed || m.frame !== p.frame_index ? (
        <div className="actions">
          {m.frame === p.frame_index ? <Button kind="quiet" onClick={() => m.goTo(p.end_frame_index)}>See where it goes</Button> : <Button kind="quiet" onClick={() => m.goTo(p.frame_index)}>Back to the pass</Button>}
        </div>
      ) : null}
    </Section>
  );
}

/** The frame picked, on the right. */
export function MomentDetails({ moment: m, chosenFrame, note, onNote, onUse, busy, children }: {
  readonly moment: Moment;
  /** The frame the incident is about (null: not chosen yet). */
  readonly chosenFrame: number | null;
  readonly note: string;
  readonly onNote: (text: string) => void;
  readonly onUse: () => void;
  readonly busy: boolean;
  readonly children?: ReactNode;
}) {
  const off = chosenFrame === null ? null : m.frame - chosenFrame;
  const ball = m.ball(m.frame);
  const k = m.width / 1280;
  const likely = m.likely.get(m.frame);
  const details = m.details;
  return (
    <>
      <Section>
        {ball ? <CloseUp src={m.src} width={m.width} height={m.height} around={[ball[0] - 12 * k, ball[1] - 20 * k, 170 * k]} label="The ball, enlarged" /> : null}
        <div className="time">
          <strong>{clock(m.time(m.frame))}</strong>
          {off === null ? (likely !== undefined ? <span>{Math.round(likely * 100)}% likely</span> : null) : (
            <span data-chosen={off === 0 || undefined}>{off === 0 ? <><Icon name="check" />Chosen</> : `${plural(Math.abs(off), 'frame')} ${off < 0 ? 'before' : 'after'}`}</span>
          )}
        </div>
        <p className="note">Choose the first frame where the ball leaves the passer’s foot. Someone sprinting covers about {Math.round((8 * m.frameSeconds * 100) / 5) * 5} cm in one frame.</p>
        {chosenFrame !== null && off !== 0 ? (
          <div className="actions">
            <Button disabled={!m.settled || busy} onClick={onUse} tip="Starts a new incident at this frame. This one is kept.">Use this frame</Button>
            <Button kind="quiet" onClick={() => m.goTo(chosenFrame)}>Back to {clock(m.time(chosenFrame))}</Button>
          </div>
        ) : null}
        {children}
      </Section>
      <PassDetails moment={m} />
      <Section title="Note">
        <textarea className="textarea" aria-label="Note" rows={2} maxLength={2000} placeholder="Who passes to whom, or anything to find it by" defaultValue={note} onChange={(e) => onNote(e.target.value)} />
      </Section>
      {details !== null ? (
        <Section title="Video">
          <Facts rows={[
            ['File', m.video?.file_name ?? ''],
            ['Frame', `${m.frame} of ${m.count - 1}`],
            ['Frame rate', details.measured_frame_rate === null ? 'unknown' : `${Number(details.measured_frame_rate.toFixed(2))} per second${details.is_variable_frame_rate ? ', varies' : ''}`],
          ]} />
          {/* That the rate varies is said above; times come from the frames themselves, so nothing is lost by it. */}
          {details.warnings.filter((w) => !w.startsWith('Variable frame rate')).map((w) => <p key={w} className="note"><em>{w}</em></p>)}
        </Section>
      ) : null}
    </>
  );
}

/** Under the picture: playing, the whole video, and the frames round this one. */
export function Frames({ moment: m, chosenFrame }: { readonly moment: Moment; readonly chosenFrame: number | null }) {
  if (m.timeline === null || m.videoId === null) return null;
  const last = m.count - 1;
  const share = (f: number) => `${(f / Math.max(1, last)) * 100}%`;
  const k = m.width / 1280;
  const pts = m.timeline.pts;
  return (
    <footer className="frames" aria-label="Frames">
      <div>
        <IconButton icon="back" label="Previous frame" keys="←" disabled={m.frame === 0} onClick={() => m.step(-1)} />
        <IconButton icon={m.playing ? 'pause' : 'play'} label={m.playing ? 'Pause' : 'Play'} keys="Space" onClick={m.toggle} />
        <IconButton icon="next" label="Next frame" keys="→" disabled={m.frame === last} onClick={() => m.step(1)} />
        <output>{clock(m.time(m.frame))}</output>
        <div className="clip">
          <i className="clip__here" style={{ left: share(m.strip[0] ?? 0), width: share((m.strip.at(-1) ?? 0) - (m.strip[0] ?? 0)) }} />
          {(m.scans.status?.touches ?? []).filter((t) => (m.passes === null ? t.shown : m.passOf.get(t.id)?.shown)).map((t) => <i key={t.id} className="clip__touch" style={{ left: share(t.frame_index) }} />)}
          {chosenFrame !== null ? <i className="clip__chosen" style={{ left: share(chosenFrame) }} /> : null}
          <b style={{ left: share(m.frame) }} />
          <input type="range" aria-label="Go through the video" min={0} max={last} step={1} value={m.frame} aria-valuetext={clock(m.time(m.frame))} onChange={(e) => m.goTo(Number(e.target.value))} />
        </div>
        <span>{clock(m.time(last), 0)}</span>
        <Select kind="view" label="Speed" value={String(m.speed)} onChange={(v) => m.setSpeed(Number(v))} options={[['1', 'Full speed'], ['0.5', 'Half speed'], ['0.25', 'Quarter speed'], ['0.1', 'A tenth']]} />
      </div>
      <ol>
        {m.strip.map((f) => {
          const ball = m.ball(f);
          const likely = m.likely.get(f);
          const off = chosenFrame === null ? null : f - chosenFrame;
          return (
            <li key={f}>
              <button type="button" aria-label={`Frame ${f}`} aria-pressed={f === m.frame} data-chosen={off === 0 || undefined} onClick={() => m.goTo(f)}>
                {ball ? (
                  <svg viewBox={`${ball[0] - 46 * k} ${ball[1] - 80 * k} ${92 * k} ${110 * k}`} preserveAspectRatio="xMidYMid slice" aria-hidden="true">
                    <image href={frameImageUrl(m.videoId!, pts[f], { quality: 80 })} width={m.width} height={m.height} />
                  </svg>
                ) : <img src={frameThumbnailUrl(m.videoId!, pts[f], 240)} alt="" draggable={false} />}
                <span>{off === 0 ? 'Pass' : likely !== undefined ? `${Math.round(likely * 100)}%` : off !== null && Math.abs(off) < 100 ? `${off < 0 ? '−' : '+'}${Math.abs(off)}` : clock(m.time(f)).slice(-5)}</span>
              </button>
            </li>
          );
        })}
      </ol>
    </footer>
  );
}
