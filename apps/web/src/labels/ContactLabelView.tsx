import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FrameViewport } from '../video/FrameViewport';
import { isTyping } from '../video/keys';
import {
  addSeen,
  adjacentFrame,
  CONTACT_KINDS,
  getLabelClip,
  getLabelFrame,
  isSeen,
  KIND_KEYS,
  labelFrameImageUrl,
  listLabelClips,
  markContact,
  nearestSuggestion,
  pendingSuggestions,
  removeContact,
  saveLabels,
  seenCount,
  updateContact,
  type ContactKind,
  type ContactLabel,
  type ContactSuggestion,
  type FrameRange,
  type LabelClip,
  type LabelClipSummary,
  type LabelFrame,
  type LabelPerson,
} from './contact-labels-api';
import { ContactLabelOverlay } from './ContactLabelOverlay';
import '../video/video.css';
import './labels.css';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));
const SPEEDS = [0.25, 0.5, 1] as const;
const PREFETCH_AHEAD = 10;
const PREFETCH_BEHIND = 3;
/** Seen frames are saved this long after the last step (labels save at once). */
const SEEN_SAVE_MS = 3000;

type SaveState = { state: 'idle' | 'saving' | 'saved' } | { state: 'failed'; error: string };
type Change = Partial<{ labels: readonly ContactLabel[]; complete: boolean; dismissed: readonly number[] }>;

const withSeen = (ranges: readonly FrameRange[], frame: number) => (isSeen(ranges, frame) ? ranges : addSeen(ranges, frame));

function suggestionText(s: ContactSuggestion, frame: number): string {
  const d = s.frame - frame;
  const where = d === 0 ? 'here' : `${Math.abs(d)} frame${Math.abs(d) === 1 ? '' : 's'} ${d > 0 ? 'later' : 'earlier'}`;
  const part = s.part ? `, ${s.part.replace('_', ' ')}` : '';
  return `${s.kind}${part}, ${Math.round(s.confidence * 100)}%${s.onset ? ', kicked from rest' : ''} (${where})`;
}

/**
 * Shows `url` once loaded, keeping the previous frame on screen until then,
 * and loads the frames around it ahead of time so stepping and playing are
 * smooth.
 */
function useFrameImage(url: string | null, around: readonly string[]): string | null {
  const [shown, setShown] = useState<string | null>(null);
  const cache = useRef(new Map<string, HTMLImageElement>());
  const aroundKey = around.join('|');
  useEffect(() => {
    if (url === null) return;
    const images = cache.current;
    const load = (src: string) => {
      let image = images.get(src);
      if (!image) {
        image = new Image();
        image.src = src;
        images.set(src, image);
      }
      return image;
    };
    const image = load(url);
    let cancelled = false;
    const onLoad = () => {
      if (!cancelled) setShown(url);
    };
    if (image.complete && image.naturalWidth > 0) setShown(url);
    else image.addEventListener('load', onLoad);
    for (const src of aroundKey ? aroundKey.split('|') : []) load(src);
    if (images.size > 80) {
      const keep = new Set([url, ...aroundKey.split('|')]);
      for (const key of [...images.keys()]) {
        if (images.size <= 50) break;
        if (!keep.has(key)) images.delete(key);
      }
    }
    return () => {
      cancelled = true;
      image.removeEventListener('load', onLoad);
    };
  }, [url, aroundKey]);
  return shown;
}

function inBox(person: LabelPerson, point: { x: number; y: number }): boolean {
  const [x0, y0, x1, y1] = person.box;
  return point.x >= x0 && point.x <= x1 && point.y >= y0 && point.y <= y1;
}

/** The smallest box under the point (the nearest person when boxes overlap). */
function personAt(frame: LabelFrame | null, point: { x: number; y: number }): LabelPerson | null {
  if (frame === null) return null;
  const hits = frame.people.filter((p) => p.track_id !== null && inBox(p, point));
  if (!hits.length) return null;
  const area = (p: LabelPerson) => (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]);
  return hits.reduce((a, b) => (area(b) < area(a) ? b : a));
}

/**
 * Hand labelling of ball contacts in SoccerNet GSR clips: the ground truth
 * that pass detection is measured against. Step through a clip, mark each
 * frame where a player touches the ball, and say with what.
 */
export function ContactLabelView({ active }: { readonly active: boolean }) {
  const [clips, setClips] = useState<LabelClipSummary[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [chosen, setChosen] = useState<{ split: string; clip: string } | null>(null);
  const [clip, setClip] = useState<LabelClip | null>(null);
  const [clipError, setClipError] = useState<string | null>(null);
  const [labels, setLabels] = useState<readonly ContactLabel[]>([]);
  const [complete, setComplete] = useState(false);
  const [dismissed, setDismissed] = useState<readonly number[]>([]);
  const [seen, setSeen] = useState<readonly FrameRange[]>([]);
  const [hideSuggestions, setHideSuggestions] = useState(false);
  const savedSeen = useRef<readonly FrameRange[]>([]);
  const [frame, setFrame] = useState(0);
  const [frameInfo, setFrameInfo] = useState<LabelFrame | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(0.5);
  const [trail, setTrail] = useState(true);
  const [save, setSave] = useState<SaveState>({ state: 'idle' });
  const saving = useRef<Promise<unknown>>(Promise.resolve());

  useEffect(() => {
    if (!active || clips !== null) return;
    const controller = new AbortController();
    listLabelClips(controller.signal)
      .then(setClips)
      .catch((err) => {
        if (!controller.signal.aborted) setListError(message(err));
      });
    return () => controller.abort();
  }, [active, clips]);

  useEffect(() => {
    if (chosen === null) return;
    const controller = new AbortController();
    getLabelClip(chosen.split, chosen.clip, controller.signal)
      .then((loaded) => {
        const firstSeen = addSeen(loaded.labels.seen ?? [], 0);
        savedSeen.current = firstSeen;
        setClip(loaded);
        setLabels(loaded.labels.labels);
        setComplete(loaded.labels.complete);
        setDismissed(loaded.labels.dismissed ?? []);
        setSeen(firstSeen);
        // On test clips the detector's suggestions start hidden, so they do not steer the labels it is scored on.
        setHideSuggestions(loaded.split === 'test');
        setFrame(0);
        setSave({ state: 'idle' });
      })
      .catch((err) => {
        if (!controller.signal.aborted) setClipError(message(err));
      });
    return () => controller.abort();
  }, [chosen]);

  const count = clip?.frames_labelled ?? 0;
  const go = useCallback(
    (to: number) => {
      const f = Math.max(0, Math.min(count - 1, to));
      setFrame(f);
      setSeen((r) => withSeen(r, f));
    },
    [count],
  );

  useEffect(() => {
    if (clip === null) return;
    const controller = new AbortController();
    getLabelFrame(clip.split, clip.clip, frame, controller.signal)
      .then(setFrameInfo)
      .catch(() => {
        if (!controller.signal.aborted) setFrameInfo(null);
      });
    return () => controller.abort();
  }, [clip, frame]);

  const url = clip !== null ? labelFrameImageUrl(clip.split, clip.clip, frame) : null;
  const around = useMemo(() => {
    if (clip === null) return [];
    const out: string[] = [];
    for (let d = 1; d <= PREFETCH_AHEAD; d += 1) if (frame + d < count) out.push(labelFrameImageUrl(clip.split, clip.clip, frame + d));
    for (let d = 1; d <= PREFETCH_BEHIND; d += 1) if (frame - d >= 0) out.push(labelFrameImageUrl(clip.split, clip.clip, frame - d));
    return out;
  }, [clip, frame, count]);
  const shown = useFrameImage(url, around);
  const current = shown !== null && shown === url;

  // Playback: one frame per tick, waiting for a frame that has not loaded.
  const latestShown = useRef({ current, frame });
  useEffect(() => {
    latestShown.current = { current, frame };
  });
  useEffect(() => {
    if (!playing || clip === null) return;
    const id = window.setInterval(() => {
      const now = latestShown.current;
      if (now.frame >= count - 1) setPlaying(false);
      else if (now.current) {
        setFrame(now.frame + 1);
        setSeen((r) => withSeen(r, now.frame + 1));
      }
    }, 1000 / (clip.fps * speed));
    return () => window.clearInterval(id);
  }, [playing, clip, speed, count]);

  // The latest values, for saving several changes in a row before a render.
  const state = useRef({ labels, complete, dismissed, seen });
  useEffect(() => {
    state.current = { labels, complete, dismissed, seen };
  });

  const persist = useCallback(
    (change: Change) => {
      if (clip === null) return;
      const next = { ...state.current, ...change };
      state.current = next;
      savedSeen.current = next.seen;
      setLabels(next.labels);
      setComplete(next.complete);
      setDismissed(next.dismissed);
      setSave({ state: 'saving' });
      const { split, clip: name } = clip;
      saving.current = saving.current
        .then(() => saveLabels(split, name, next))
        .then(
          () => {
            setSave({ state: 'saved' });
            setClips((list) =>
              list?.map((c) =>
                c.split === split && c.clip === name
                  ? { ...c, labels: next.labels.length, complete: next.complete, seen_frames: seenCount(next.seen, count) }
                  : c,
              ) ?? list,
            );
          },
          (err) => setSave({ state: 'failed', error: message(err) }),
        );
    },
    [clip, count],
  );

  // Frames looked at are saved a little after stepping stops.
  useEffect(() => {
    if (clip === null || seen === savedSeen.current) return;
    const id = window.setTimeout(() => persist({}), SEEN_SAVE_MS);
    return () => window.clearTimeout(id);
  }, [clip, seen, persist]);

  const here = labels.find((l) => l.frame === frame) ?? null;
  const radius = clip?.suggestion_radius ?? 3;
  const pending = useMemo(
    () => (clip === null || hideSuggestions ? [] : pendingSuggestions(clip.suggestions, labels, dismissed, radius)),
    [clip, hideSuggestions, labels, dismissed, radius],
  );
  const near = here === null ? nearestSuggestion(pending, frame, radius) : null;
  const seenFrames = seenCount(seen, count);

  const latest = useRef({ labels, dismissed, frame, here, near, pending, persist, go, count });
  useEffect(() => {
    latest.current = { labels, dismissed, frame, here, near, pending, persist, go, count };
  });
  useEffect(() => {
    if (!active || clip === null) return;
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || event.altKey || event.ctrlKey || event.metaKey) return;
      const now = latest.current;
      const key = event.key;
      const lower = key.toLowerCase();
      if (key === 'ArrowLeft' || key === 'ArrowRight') {
        event.preventDefault();
        setPlaying(false);
        now.go(now.frame + (key === 'ArrowLeft' ? -1 : 1) * (event.shiftKey ? 5 : 1));
      } else if (key === ' ') {
        event.preventDefault();
        setPlaying((p) => !p);
      } else if (key === 'Home') {
        event.preventDefault();
        now.go(0);
      } else if (lower in KIND_KEYS) {
        event.preventDefault();
        setPlaying(false);
        now.persist({ labels: markContact(now.labels, now.frame, KIND_KEYS[lower]) });
      } else if ((key === 'Delete' || key === 'Backspace' || lower === 'x') && now.here) {
        event.preventDefault();
        now.persist({ labels: removeContact(now.labels, now.frame) });
      } else if ((key === 'Delete' || key === 'Backspace' || lower === 'x') && now.near) {
        event.preventDefault();
        now.persist({ dismissed: [...now.dismissed, now.near.frame] });
      } else if (lower === 's' && now.here) {
        event.preventDefault();
        now.persist({ labels: updateContact(now.labels, now.frame, { sure: !now.here.sure }) });
      } else if (lower === 'v' && now.here) {
        event.preventDefault();
        now.persist({ labels: updateContact(now.labels, now.frame, { visible_contact: !now.here.visible_contact }) });
      } else if (lower === 'n' || lower === 'p') {
        event.preventDefault();
        const marks = [...now.labels.map((l) => l.frame), ...now.pending.map((s) => s.frame)];
        const to = adjacentFrame(marks, now.frame, lower === 'n' ? 1 : -1);
        if (to !== null) {
          setPlaying(false);
          now.go(to);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [active, clip]);

  const pick = (point: { x: number; y: number }) => {
    if (here === null) return;
    const person = personAt(frameInfo, point);
    if (person === null || person.track_id === null) return;
    const toucher = here.gt_track_id === person.track_id ? null : person.track_id;
    persist({ labels: updateContact(labels, frame, { gt_track_id: toucher }) });
  };

  const splits = useMemo(() => {
    const out = new Map<string, LabelClipSummary[]>();
    for (const c of clips ?? []) out.set(c.split, [...(out.get(c.split) ?? []), c]);
    return out;
  }, [clips]);

  const overlay =
    clip !== null && current ? (
      <ContactLabelOverlay
        width={clip.width}
        height={clip.height}
        frame={frame}
        ball={clip.ball}
        people={frameInfo?.frame === frame ? frameInfo.people : []}
        label={here}
        trail={trail}
      />
    ) : undefined;

  return (
    <section className="frame-tool" aria-label="Contact labels">
      <header className="frame-tool__header">
        <h1>Contact labels</h1>
        <p className="frame-tool__hint">
          Mark every touch of the ball in SoccerNet GSR clips, at its frame 2: the frame where the foot or head is on
          the ball. This is the ground truth pass detection is measured against.
        </p>
      </header>
      <div className="frame-tool__body">
        <div className="frame-tool__main">
          {clipError ? <p className="frame-tool__error">{clipError}</p> : null}
          {clip === null ? (
            <p className="frame-tool__hint">{chosen === null ? 'Choose a clip to label.' : 'Loading the clip…'}</p>
          ) : (
            <>
              <FrameViewport
                key={`${clip.split}/${clip.clip}`}
                src={shown}
                width={clip.width}
                height={clip.height}
                alt={`Frame ${frame + 1} of ${clip.clip}`}
                overlay={overlay}
                onPick={here !== null ? pick : undefined}
                isClickable={here !== null ? (point) => personAt(frameInfo, point) !== null : undefined}
              />
              <p className="frame-tool__status" aria-live="polite">
                {`${clip.split}/${clip.clip} · frame ${frame + 1} of ${count} (position ${frame}) · ${(frame / clip.fps).toFixed(2)} s`}
                {here !== null ? ` · contact: ${here.kind}` : ''}
                {near !== null ? ` · suggested: ${suggestionText(near, frame)}` : ''}
                {current ? '' : ' · loading…'}
              </p>
              <input
                className="contact-labels__timeline"
                type="range"
                min={0}
                max={Math.max(count - 1, 0)}
                value={frame}
                aria-label="Frame"
                onChange={(event) => {
                  setPlaying(false);
                  go(Number(event.target.value));
                }}
              />
              <ContactTicks labels={labels} suggestions={pending} count={count} current={frame} onPick={go} />
              <div className="playback__buttons" role="group" aria-label="Clip navigation">
                <button type="button" aria-label="Back five frames" onClick={() => go(frame - 5)} disabled={frame <= 0}>
                  ◀ 5
                </button>
                <button type="button" aria-label="Previous frame" onClick={() => go(frame - 1)} disabled={frame <= 0}>
                  ◀ 1
                </button>
                <button type="button" onClick={() => setPlaying((p) => !p)}>
                  {playing ? 'Pause' : 'Play'}
                </button>
                <button type="button" aria-label="Next frame" onClick={() => go(frame + 1)} disabled={frame >= count - 1}>
                  1 ▶
                </button>
                <button type="button" aria-label="Forward five frames" onClick={() => go(frame + 5)} disabled={frame >= count - 1}>
                  5 ▶
                </button>
                <label className="playback__speed">
                  Speed
                  <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
                    {SPEEDS.map((s) => (
                      <option key={s} value={s}>
                        {s}×
                      </option>
                    ))}
                  </select>
                </label>
                <label className="playback__speed">
                  <input type="checkbox" checked={trail} onChange={(event) => setTrail(event.target.checked)} />
                  Ball trail
                </label>
              </div>
              <p className="frame-tool__hint">
                ← → one frame (Shift: five) · Space play/pause · F foot, H head, B body, G hand, U unknown: mark a
                contact here · X/Delete remove it, or dismiss the suggestion near here · S sure/unsure · V touch
                seen/between frames · N/P next/previous contact or suggestion · click a player to say who touched it
              </p>
            </>
          )}
        </div>
        <aside className="frame-tool__side">
          <section className="frame-panel" aria-label="Clips">
            <h2>Clips</h2>
            {listError ? <p className="frame-tool__error">{listError}</p> : null}
            {clips === null && !listError ? <p className="frame-panel__note">Loading…</p> : null}
            {[...splits.entries()].map(([split, list]) => (
              <label key={split} className="frame-panel__row">
                {split}
                <select
                  value={chosen?.split === split ? chosen.clip : ''}
                  onChange={(event) => {
                    if (!event.target.value) return;
                    setClip(null);
                    setClipError(null);
                    setPlaying(false);
                    setChosen({ split, clip: event.target.value });
                  }}
                >
                  <option value="">Choose…</option>
                  {list.map((c) => (
                    <option key={c.clip} value={c.clip}>
                      {`${c.clip} · ${c.labels} contact${c.labels === 1 ? '' : 's'} · ${Math.round(
                        (100 * c.seen_frames) / Math.max(c.frames_labelled, 1),
                      )}% seen${c.complete ? ' · done' : ''}`}
                    </option>
                  ))}
                </select>
              </label>
            ))}
            <p className="frame-panel__note">
              Label every valid clip (used to tune the detector) and a third of the test clips (scored once, at the
              end). The boxes are GSR’s own; the blue marks are the detector’s suggestions (faint: less likely).
            </p>
          </section>
          {clip !== null ? (
            <>
              <ContactEditor
                label={here}
                frame={frame}
                onMark={(kind) => persist({ labels: markContact(labels, frame, kind) })}
                onChange={(change) => persist({ labels: updateContact(labels, frame, change) })}
                onRemove={() => persist({ labels: removeContact(labels, frame) })}
              />
              <SuggestionPanel
                clip={clip}
                pending={pending}
                near={near}
                frame={frame}
                hidden={hideSuggestions}
                onHide={setHideSuggestions}
                onDismiss={(s) => persist({ dismissed: [...dismissed, s.frame] })}
              />
              <section className="frame-panel" aria-label="Contacts in this clip">
                <h2>{`Contacts (${labels.length})`}</h2>
                <ol className="contact-labels__list">
                  {labels.map((l) => (
                    <li key={l.frame}>
                      <button type="button" aria-pressed={l.frame === frame} onClick={() => go(l.frame)}>
                        {`${l.frame} · ${l.kind}${l.sure ? '' : ' · unsure'}${l.visible_contact ? '' : ' · between'}${
                          l.gt_track_id !== null ? ` · #${l.gt_track_id}` : ''
                        }`}
                      </button>
                    </li>
                  ))}
                </ol>
                <label className="frame-panel__row">
                  <input
                    type="checkbox"
                    checked={complete}
                    onChange={(event) => persist({ complete: event.target.checked })}
                  />
                  Every contact in this clip is labelled
                </label>
                <p className="frame-panel__note">{`Looked at ${seenFrames} of ${count} frames.`}</p>
                {complete && seenFrames < count ? (
                  <p className="frame-tool__error">
                    Some frames were never looked at: a touch there would count as one the detector missed or
                    invented.
                  </p>
                ) : null}
                <p className="frame-panel__note" aria-live="polite">
                  {save.state === 'saving'
                    ? 'Saving…'
                    : save.state === 'saved'
                      ? 'Saved.'
                      : save.state === 'failed'
                        ? `Not saved: ${save.error}`
                        : 'Changes are saved as you make them.'}
                </p>
              </section>
            </>
          ) : null}
        </aside>
      </div>
    </section>
  );
}

interface ContactEditorProps {
  readonly label: ContactLabel | null;
  readonly frame: number;
  readonly onMark: (kind: ContactKind) => void;
  readonly onChange: (change: Partial<Omit<ContactLabel, 'frame'>>) => void;
  readonly onRemove: () => void;
}

function ContactEditor({ label, frame, onMark, onChange, onRemove }: ContactEditorProps) {
  return (
    <section className="frame-panel" aria-label="Contact at this frame">
      <h2>{`Frame ${frame}`}</h2>
      <div className="contact-labels__kinds" role="group" aria-label="Body part">
        {CONTACT_KINDS.map((kind) => (
          <button key={kind} type="button" aria-pressed={label?.kind === kind} onClick={() => onMark(kind)}>
            {kind}
          </button>
        ))}
      </div>
      {label !== null ? (
        <>
          <label className="frame-panel__row">
            <input type="checkbox" checked={label.sure} onChange={(event) => onChange({ sure: event.target.checked })} />
            Sure of the touch and its frame
          </label>
          <label className="frame-panel__row">
            <input
              type="checkbox"
              checked={label.visible_contact}
              onChange={(event) => onChange({ visible_contact: event.target.checked })}
            />
            The touch is seen in this frame
          </label>
          <p className="frame-panel__note">
            {label.gt_track_id !== null
              ? `Touched by GSR track #${label.gt_track_id} (click them again to clear).`
              : 'Click the player who touched it.'}
          </p>
          <button type="button" onClick={onRemove}>
            Remove this contact
          </button>
        </>
      ) : (
        <p className="frame-panel__note">
          No contact here. Mark frame 2: the frame where the foot or head is on the ball (the middle one if several
          show it). If none shows it, mark the frame nearest the contact and untick “seen”.
        </p>
      )}
    </section>
  );
}

interface SuggestionPanelProps {
  readonly clip: LabelClip;
  readonly pending: readonly ContactSuggestion[];
  readonly near: ContactSuggestion | null;
  readonly frame: number;
  readonly hidden: boolean;
  readonly onHide: (hidden: boolean) => void;
  readonly onDismiss: (suggestion: ContactSuggestion) => void;
}

function SuggestionPanel({ clip, pending, near, frame, hidden, onHide, onDismiss }: SuggestionPanelProps) {
  const total = clip.suggestions.length;
  return (
    <section className="frame-panel" aria-label="Suggestions">
      <h2>Suggestions</h2>
      {total === 0 ? (
        <p className="frame-panel__note">
          None for this clip. They are made with “evaluation pass-detection --suggest --split {clip.split}”.
        </p>
      ) : (
        <>
          <label className="frame-panel__row">
            <input type="checkbox" checked={hidden} onChange={(event) => onHide(event.target.checked)} />
            Hide the detector’s suggestions
          </label>
          {!hidden ? (
            <p className="frame-panel__note">{`${pending.length} of ${total} still to check.`}</p>
          ) : null}
          {near !== null ? (
            <>
              <p className="frame-panel__note">{`Suggested: ${suggestionText(near, frame)}.`}</p>
              <button type="button" onClick={() => onDismiss(near)}>
                Not a touch (X)
              </button>
            </>
          ) : null}
          <p className="frame-panel__note">
            A suggestion is the detector’s guess, often a frame or two off. Step to frame 2 and mark it yourself, or
            dismiss it. A label within {clip.suggestion_radius} frames takes it up.
          </p>
        </>
      )}
    </section>
  );
}

function ContactTicks({
  labels,
  suggestions,
  count,
  current,
  onPick,
}: {
  readonly labels: readonly ContactLabel[];
  readonly suggestions: readonly ContactSuggestion[];
  readonly count: number;
  readonly current: number;
  readonly onPick: (frame: number) => void;
}) {
  const span = Math.max(count - 1, 1);
  return (
    <svg className="contact-labels__ticks" viewBox="0 0 1000 14" preserveAspectRatio="none" aria-label="Contacts on the clip" role="img">
      <rect x={0} y={0} width={1000} height={14} className="contact-labels__ticks-bg" />
      {suggestions.map((s) => (
        <rect
          key={`s${s.frame}`}
          data-testid="suggestion-tick"
          x={(s.frame / span) * 1000 - 2}
          y={2}
          width={4}
          height={10}
          className={s.shown ? 'contact-labels__suggestion' : 'contact-labels__suggestion contact-labels__suggestion--low'}
          onClick={() => onPick(s.frame)}
        />
      ))}
      {labels.map((l) => (
        <rect
          key={l.frame}
          x={(l.frame / span) * 1000 - 2}
          y={1}
          width={4}
          height={12}
          className={l.sure ? 'contact-labels__tick' : 'contact-labels__tick contact-labels__tick--unsure'}
          onClick={() => onPick(l.frame)}
        />
      ))}
      <rect x={(current / span) * 1000 - 0.75} y={0} width={1.5} height={14} className="contact-labels__now" />
    </svg>
  );
}
