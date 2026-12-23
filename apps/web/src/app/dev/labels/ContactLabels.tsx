/**
 * Marking every touch of the ball in SoccerNet GSR clips, at the frame where
 * the foot or head is on it: what finding passes is fitted on and scored
 * against.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  addSeen, adjacentFrame, CONTACT_KINDS, getLabelClip, getLabelFrame, isSeen, KIND_KEYS, labelFrameImageUrl, listLabelClips, markContact, nearestSuggestion, pendingSuggestions,
  removeContact, saveLabels, seenCount, updateContact, type ContactKind, type ContactLabel, type ContactSuggestion, type FrameRange, type LabelClip, type LabelFrame, type LabelPerson, type Point2,
} from '../../../labels/contact-labels-api';
import { messageOf, plural } from '../../format';
import { Picture } from '../../incident/Picture';
import type { P2 } from '../../pitch';
import { Button, Check, Facts, IconButton, Section, Segments, Select } from '../../ui/controls';
import { KIT, QUIET, WARN } from '../colours';
import { Label, path } from '../draw';
import { num, pct, words } from '../format';
import { Notes, Problem } from '../ui';
import { useRead } from '../use-read';
import { useKeys } from './use-keys';

/** Frames looked at are saved this long after the last step; labels at once. */
const SEEN_SAVE_MS = 3000;
const AHEAD = 10;
const BEHIND = 3;
/** Frames of the ball's path drawn either side. */
const TRAIL = 15;
const PINK = '#ff5c8a';

interface Labels {
  readonly labels: readonly ContactLabel[];
  readonly complete: boolean;
  /** Suggestions said to be no touch, by their frame. */
  readonly dismissed: readonly number[];
  readonly seen: readonly FrameRange[];
}
type Saving = { readonly state: 'idle' | 'saving' | 'saved' } | { readonly state: 'failed'; readonly error: string };

const saidOf = (s: ContactSuggestion, frame: number) => `${s.kind}${s.part ? `, ${words(s.part)}` : ''}, ${pct(s.confidence)}${s.onset ? ', from rest' : ''} (${s.frame === frame ? 'here' : `${plural(Math.abs(s.frame - frame), 'frame')} ${s.frame > frame ? 'later' : 'earlier'}`})`;

/** The picture, once it is loaded: the one before stays until then. Those around it are loaded ahead. */
function usePicture(url: string | null, around: readonly string[]): string | null {
  const [shown, setShown] = useState<string | null>(null);
  const cache = useRef(new Map<string, HTMLImageElement>());
  const key = around.join('|');
  useEffect(() => {
    if (url === null) return;
    const images = cache.current;
    const load = (src: string) => {
      const image = images.get(src) ?? new Image();
      if (!images.has(src)) {
        image.src = src;
        images.set(src, image);
      }
      return image;
    };
    const image = load(url);
    let live = true;
    const done = () => { if (live) setShown(url); };
    if (image.complete && image.naturalWidth > 0) done();
    else image.addEventListener('load', done);
    const wanted = key ? key.split('|') : [];
    for (const src of wanted) load(src);
    const keep = new Set([url, ...wanted]);
    for (const src of [...images.keys()]) if (images.size > 60 && !keep.has(src)) images.delete(src);
    return () => {
      live = false;
      image.removeEventListener('load', done);
    };
  }, [url, key]);
  return shown;
}

/** The smallest box at a spot: the nearest person, where boxes overlap. */
function personAt(frame: LabelFrame | null, [x, y]: P2): LabelPerson | null {
  const area = ({ box: b }: LabelPerson) => (b[2] - b[0]) * (b[3] - b[1]);
  return [...(frame?.people ?? [])].filter(({ track_id, box: b }) => track_id !== null && x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]).sort((p, q) => area(p) - area(q))[0] ?? null;
}
/** Where the ball was seen without a gap, as lines. */
function runs(ball: readonly (Point2 | null)[], from: number, to: number): string[] {
  const out: Point2[][] = [[]];
  for (let f = Math.max(0, from); f <= Math.min(ball.length - 1, to); f += 1) {
    const p = ball[f];
    if (p === null) out.push([]);
    else out[out.length - 1].push(p);
  }
  return out.filter((r) => r.length > 1).map(path);
}

function Drawing({ clip, frame, info, label, trail, u }: { readonly clip: LabelClip; readonly frame: number; readonly info: LabelFrame | null; readonly label: ContactLabel | null; readonly trail: boolean; readonly u: number }) {
  const ball = clip.ball[frame] ?? null;
  const team = { left: KIT[0], right: KIT[1] } as Readonly<Record<string, string>>;
  return (
    <g fill="none">
      {(info?.people ?? []).map((p, i) => {
        const on = label !== null && p.track_id !== null && p.track_id === label.gt_track_id;
        const colour = on ? '#fff' : (team[p.team ?? ''] ?? QUIET);
        const [x0, y0, x1, y1] = p.box;
        return (
          <g key={`${p.track_id} ${i}`}>
            <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} stroke={colour} strokeOpacity={on ? 1 : 0.6} strokeWidth={(on ? 2.5 : 1) * u} />
            {p.track_id !== null ? <Label x={x0} y={y0 - 3 * u} u={u} colour={colour}>{p.track_id}</Label> : null}
          </g>
        );
      })}
      {trail ? runs(clip.ball, frame - TRAIL, frame).map((d, i) => <path key={`b${i}`} d={d} stroke="#fff" strokeOpacity={0.8} strokeWidth={1.5 * u} />) : null}
      {trail ? runs(clip.ball, frame, frame + TRAIL).map((d, i) => <path key={`a${i}`} d={d} stroke={WARN} strokeOpacity={0.8} strokeWidth={1.25 * u} strokeDasharray={`${4 * u} ${3 * u}`} />) : null}
      {ball !== null ? <circle cx={ball[0]} cy={ball[1]} r={12 * u} stroke={label !== null ? PINK : '#fff'} strokeWidth={(label !== null ? 2.5 : 1.5) * u} /> : null}
      {label !== null && ball !== null ? <Label x={ball[0] + 16 * u} y={ball[1] - 12 * u} u={1.2 * u} colour={PINK}>{label.kind}{label.sure ? '' : '?'}</Label> : null}
    </g>
  );
}

function Clip({ clip, active, onSaved }: { readonly clip: LabelClip; readonly active: boolean; readonly onSaved: () => void }) {
  const count = clip.frames_labelled;
  const [frame, setFrame] = useState(0);
  const [held, setHeld] = useState<Labels>(() => ({ labels: clip.labels.labels, complete: clip.labels.complete, dismissed: clip.labels.dismissed ?? [], seen: addSeen(clip.labels.seen ?? [], 0) }));
  // On test clips the detector's guesses start hidden, so that they do not steer the labels it is scored on.
  const [hidden, setHidden] = useState(clip.split === 'test');
  const [info, setInfo] = useState<LabelFrame | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState('0.5');
  const [trail, setTrail] = useState(true);
  const [saving, setSaving] = useState<Saving>({ state: 'idle' });
  const { labels, complete, dismissed, seen } = held;

  const latest = useRef(held);
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const savedSeen = useRef(held.seen);
  /** One save after another, each with all there is by then. */
  const save = useCallback((part: Partial<Labels>) => {
    const next = { ...latest.current, ...part };
    latest.current = next;
    savedSeen.current = next.seen;
    setHeld(next);
    setSaving({ state: 'saving' });
    queue.current = queue.current.then(() => saveLabels(clip.split, clip.clip, next)).then(() => {
      setSaving({ state: 'saved' });
      onSaved();
    }, (err: unknown) => setSaving({ state: 'failed', error: messageOf(err) }));
  }, [clip, onSaved]);
  useEffect(() => {
    if (seen === savedSeen.current) return;
    const timer = window.setTimeout(() => save({}), SEEN_SAVE_MS);
    return () => window.clearTimeout(timer);
  }, [seen, save]);

  const show = useCallback((to: number) => {
    const f = Math.max(0, Math.min(count - 1, to));
    setFrame(f);
    if (!isSeen(latest.current.seen, f)) {
      latest.current = { ...latest.current, seen: addSeen(latest.current.seen, f) };
      setHeld(latest.current);
    }
  }, [count]);
  const go = (to: number) => {
    setPlaying(false);
    show(to);
  };
  useEffect(() => {
    const controller = new AbortController();
    getLabelFrame(clip.split, clip.clip, frame, controller.signal).then(setInfo, () => { if (!controller.signal.aborted) setInfo(null); });
    return () => controller.abort();
  }, [clip, frame]);
  const url = (f: number) => labelFrameImageUrl(clip.split, clip.clip, f);
  const around = Array.from({ length: AHEAD + BEHIND + 1 }, (_, i) => frame - BEHIND + i).filter((f) => f !== frame && f >= 0 && f < count).map(url);
  const shown = usePicture(url(frame), around);
  const there = shown === url(frame);

  // One frame a tick, waiting for one that is not loaded yet.
  const tick = useRef(() => {});
  useEffect(() => {
    tick.current = () => {
      if (frame >= count - 1) setPlaying(false);
      else if (there) show(frame + 1);
    };
  });
  const runsNow = playing && active;
  useEffect(() => {
    if (!runsNow) return;
    const timer = window.setInterval(() => tick.current(), 1000 / (clip.fps * Number(speed)));
    return () => window.clearInterval(timer);
  }, [runsNow, clip.fps, speed]);

  const here = labels.find((l) => l.frame === frame) ?? null;
  const radius = clip.suggestion_radius ?? 3;
  const pending = useMemo(() => (hidden ? [] : pendingSuggestions(clip.suggestions, labels, dismissed, radius)), [hidden, clip.suggestions, labels, dismissed, radius]);
  const near = here === null ? nearestSuggestion(pending, frame, radius) : null;
  const mark = (kind: ContactKind) => { setPlaying(false); save({ labels: markContact(labels, frame, kind) }); };
  const change = (to: Partial<Omit<ContactLabel, 'frame'>>) => save({ labels: updateContact(labels, frame, to) });
  const drop = () => save({ labels: removeContact(labels, frame) });
  const dismiss = (s: ContactSuggestion) => save({ dismissed: [...dismissed, s.frame] });

  useKeys(active, (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return false;
    const key = e.key.toLowerCase();
    const gone = key === 'delete' || key === 'backspace' || key === 'x';
    if (key === 'arrowleft' || key === 'arrowright') go(frame + (key === 'arrowleft' ? -1 : 1) * (e.shiftKey ? 5 : 1));
    else if (key === ' ') setPlaying(!playing);
    else if (key === 'home') go(0);
    else if (key in KIND_KEYS) mark(KIND_KEYS[key]);
    else if (gone && here !== null) drop();
    else if (gone && near !== null) dismiss(near);
    else if (key === 's' && here !== null) change({ sure: !here.sure });
    else if (key === 'v' && here !== null) change({ visible_contact: !here.visible_contact });
    else if (key === 'n' || key === 'p') {
      const to = adjacentFrame([...labels.map((l) => l.frame), ...pending.map((s) => s.frame)], frame, key === 'n' ? 1 : -1);
      if (to !== null) go(to);
    } else return false;
    return true;
  });

  const share = (f: number) => `${(100 * f) / Math.max(1, count - 1)}%`;
  const looked = seenCount(seen, count);
  return (
    <>
      <div className="dev-label__picture">
        <Picture src={shown} width={clip.width} height={clip.height} label={`Frame ${frame} of ${clip.clip}`} hint={near !== null ? `Suggested: ${saidOf(near, frame)}` : null}
          draw={(u) => (there ? <Drawing clip={clip} frame={frame} info={info?.frame === frame ? info : null} label={here} trail={trail} u={u} /> : null)}
          onClick={(at) => {
            const p = here === null ? null : personAt(info, at);
            if (p !== null && here !== null) change({ gt_track_id: here.gt_track_id === p.track_id ? null : p.track_id });
          }} />
        <footer className="frames" aria-label="Frames of the clip">
          <div>
            <IconButton icon="back" label="Frame before" keys="←" disabled={frame === 0} onClick={() => go(frame - 1)} />
            <IconButton icon={playing ? 'pause' : 'play'} label={playing ? 'Pause' : 'Play'} keys="Space" onClick={() => setPlaying(!playing)} />
            <IconButton icon="next" label="Next frame" keys="→" disabled={frame === count - 1} onClick={() => go(frame + 1)} />
            <output>{frame}</output>
            <div className="clip">
              {pending.map((s) => <i key={`s${s.frame}`} className="clip__touch" style={{ left: share(s.frame), opacity: s.shown ? 1 : 0.4 }} />)}
              {labels.map((l) => <i key={l.frame} className="clip__chosen" style={{ left: share(l.frame), opacity: l.sure ? 1 : 0.5 }} />)}
              <b style={{ left: share(frame) }} />
              <input type="range" aria-label="Go through the clip" min={0} max={count - 1} step={1} value={frame} onChange={(e) => go(Number(e.target.value))} />
            </div>
            <span>{(frame / clip.fps).toFixed(2)} s</span>
            <Select kind="view" label="Speed" value={speed} onChange={setSpeed} options={[['1', 'Full speed'], ['0.5', 'Half speed'], ['0.25', 'Quarter speed']]} />
          </div>
        </footer>
      </div>
      <aside>
        <Section title={`Frame ${frame}`} aside={<span className="note">{saving.state === 'saving' ? 'Saving' : saving.state === 'saved' ? 'Saved' : ''}</span>}>
          <Segments label="Touched with" value={here?.kind ?? ('' as ContactKind)} options={CONTACT_KINDS.map((k) => [k, words(k)] as const)} onChange={mark} />
          {here !== null ? (
            <>
              <Check label="Sure it is a touch, at this frame" on={here.sure} onChange={(sure) => change({ sure })} />
              <Check label="The touch can be seen in it" on={here.visible_contact} onChange={(visible_contact) => change({ visible_contact })} />
              <p className="note">{here.gt_track_id === null ? 'Click who touched it.' : `Touched by ${here.gt_track_id}. Click them again to clear it.`}</p>
              <div className="actions"><Button onClick={drop}>Remove this touch</Button></div>
            </>
          ) : <p className="note">Mark the frame where the foot or head is on the ball, the middle one if several show it. If none does, mark the nearest and say it cannot be seen.</p>}
          {saving.state === 'failed' ? <Problem text={`Not saved: ${saving.error}`} /> : null}
        </Section>
        <Section title="Suggestions">
          {clip.suggestions.length === 0 ? <p className="note">None for this clip. They are made with “evaluation pass-detection --suggest --split {clip.split}”.</p> : (
            <>
              <Check label="Show the detector’s guesses" on={!hidden} onChange={(on) => setHidden(!on)} />
              {hidden ? null : <p className="note">{pending.length} of {clip.suggestions.length} still to check. One within {radius} frames of a touch you marked is taken up by it.</p>}
              {near !== null ? <div className="actions"><Button onClick={() => dismiss(near)}>Not a touch</Button></div> : null}
            </>
          )}
        </Section>
        <Section title="Touches" aside={<span className="count">{labels.length}</span>}>
          <ul className="rows">{labels.map((l) => <li key={l.frame}><button type="button" className="row" aria-pressed={l.frame === frame} onClick={() => go(l.frame)}><span>{l.frame}</span><small>{l.kind}{l.sure ? '' : ', unsure'}{l.visible_contact ? '' : ', not seen'}{l.gt_track_id === null ? '' : `, ${l.gt_track_id}`}</small></button></li>)}</ul>
          <Check label="Every touch of this clip is marked" on={complete} onChange={(on) => save({ complete: on })} />
          <p className="note">{looked < count && complete ? <em>Looked at {looked} of {count} frames: a touch in the others would count against the detector.</em> : `Looked at ${looked} of ${count} frames.`}</p>
          <Check label="Draw the ball’s path" on={trail} onChange={setTrail} />
        </Section>
        <Section title="Keys">
          <Facts rows={[['F H B G U', 'foot, head, body, hand, unknown'], ['X', 'remove, or not a touch'], ['S, V', 'sure, can be seen'], ['N, P', 'next, previous touch or guess'], ['← →', 'a frame, five with Shift']]} />
        </Section>
      </aside>
    </>
  );
}

export function ContactLabels({ active }: { readonly active: boolean }) {
  const clips = useRead(active ? 'clips' : null, listLabelClips);
  const [chosen, setChosen] = useState('');
  const [split, name] = chosen.split('/');
  const clip = useRead(chosen === '' ? null : chosen, (signal) => getLabelClip(split, name, signal));
  const { again } = clips;
  const all = clips.data ?? [];
  const pick = (
    <Section title="Clip">
      <Select label="Clip" value={chosen} onChange={setChosen} options={[['', 'Choose one'], ...all.map((c) => [`${c.split}/${c.clip}`, `${c.split}, ${c.clip}: ${plural(c.labels, 'touch', 'touches')}, ${num((100 * c.seen_frames) / Math.max(1, c.frames_labelled), 0)}% seen${c.complete ? ', done' : ''}`] as const)]} />
      <Problem text={clips.error ?? clip.error} />
      <Notes of={chosen === '' ? ['Mark every touch in the valid clips, which the detector is tuned on, and in a third of the test clips, which it is scored on once.'] : []} />
    </Section>
  );
  return (
    <div className="dev-label" style={{ gridTemplateColumns: '240px minmax(0, 1fr) 300px' }}>
      <aside style={{ border: 0, borderRight: '1px solid var(--edge)' }}>{pick}</aside>
      {clip.data !== null ? <Clip key={chosen} clip={clip.data} active={active} onSaved={again} /> : <div className="pictures"><p className="picture__wait">{chosen === '' ? 'Choose a clip on the left' : clip.error === null ? 'Opening the clip' : ''}</p></div>}
    </div>
  );
}
