import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { incidentFrameUrl } from '../video/incidents-api';
import { isTyping } from '../video/keys';
import {
  getPoseLabelOverview,
  getPoseLabelPerson,
  LABEL_BONES,
  LANDMARK_HINTS,
  nextToLabel,
  placePoint,
  pretty,
  removePoint,
  savePoseLabels,
  viewRegion,
  type PointLabel,
  type PoseLabelOverview,
  type PoseLabelPerson,
  type PoseLabelStatus,
} from './pose-labels-api';
import '../video/video.css';
import './labels.css';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));
/** Edits are saved this long after the last one. */
const SAVE_MS = 600;

type SaveState = { state: 'idle' | 'saving' | 'saved' } | { state: 'failed'; error: string };

const sideColour = (name: string) =>
  name.startsWith('left_') ? '#ff9a2e' : name.startsWith('right_') ? '#3aa0ff' : '#ffffff';

/** The frame's size, read from the image once loaded. */
function useImageSize(url: string | null): { width: number; height: number } | null {
  const [size, setSize] = useState<{ url: string; width: number; height: number } | null>(null);
  useEffect(() => {
    if (url === null) return;
    const image = new Image();
    let cancelled = false;
    image.onload = () => {
      if (!cancelled) setSize({ url, width: image.naturalWidth, height: image.naturalHeight });
    };
    image.src = url;
    return () => {
      cancelled = true;
    };
  }, [url]);
  return size && size.url === url ? size : null;
}

interface CanvasProps {
  readonly person: PoseLabelPerson;
  readonly order: readonly string[];
  readonly points: readonly PointLabel[];
  readonly current: string | null;
  readonly showBox: boolean;
  readonly pixelated: boolean;
  readonly onPlace: (u: number, v: number, hidden: boolean) => void;
  readonly onMove: (name: string, u: number, v: number) => void;
  readonly onSelect: (name: string) => void;
}

/** The person's surroundings, enlarged; click to place the current landmark, drag a point to move it. */
function PoseLabelCanvas({ person, order, points, current, showBox, pixelated, onPlace, onMove, onSelect }: CanvasProps) {
  const url = incidentFrameUrl(person.task.incident_id);
  const size = useImageSize(url);
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef<string | null>(null);
  const region = useMemo(() => viewRegion(person.task.box), [person.task.box]);
  const r = region.h / 160;

  const toSource = (event: { clientX: number; clientY: number }) => {
    const el = svg.current;
    const m = el?.getScreenCTM();
    if (!el || !m) return null;
    const { a, b, c, d, e, f } = m.inverse();
    const x = a * event.clientX + c * event.clientY + e;
    const y = b * event.clientX + d * event.clientY + f;
    return { u: Math.round(x * 10) / 10, v: Math.round(y * 10) / 10 };
  };

  const at = new Map(points.map((p) => [p.name, p]));
  const [x0, y0, x1, y1] = person.task.box;
  return (
    <svg
      ref={svg}
      className="pose-labels__canvas"
      viewBox={`${region.x} ${region.y} ${region.w} ${region.h}`}
      role="img"
      aria-label={`Person ${person.task.id}`}
      data-testid="pose-label-canvas"
      onPointerDown={(event) => {
        if (event.button !== 0 || dragging.current) return;
        const p = toSource(event);
        if (p) onPlace(p.u, p.v, event.shiftKey);
      }}
      onPointerMove={(event) => {
        if (!dragging.current) return;
        const p = toSource(event);
        if (p) onMove(dragging.current, p.u, p.v);
      }}
      onPointerUp={() => {
        dragging.current = null;
      }}
      onPointerLeave={() => {
        dragging.current = null;
      }}
    >
      {size ? (
        <image
          href={url}
          x={0}
          y={0}
          width={size.width}
          height={size.height}
          style={{ imageRendering: pixelated ? 'pixelated' : 'auto' }}
        />
      ) : null}
      {showBox ? (
        <rect
          x={x0}
          y={y0}
          width={x1 - x0}
          height={y1 - y0}
          fill="none"
          stroke="#00ff88"
          strokeOpacity={0.5}
          strokeWidth={r / 4}
          strokeDasharray={`${r} ${r}`}
        />
      ) : null}
      {LABEL_BONES.map(([a, b]) => {
        const pa = at.get(a);
        const pb = at.get(b);
        if (!pa || !pb) return null;
        return (
          <line
            key={`${a}-${b}`}
            x1={pa.u}
            y1={pa.v}
            x2={pb.u}
            y2={pb.v}
            stroke={sideColour(a === 'neck' || a === 'head_top' ? b : a)}
            strokeOpacity={0.6}
            strokeWidth={r / 3}
          />
        );
      })}
      {order.map((name) => {
        const p = at.get(name);
        if (!p) return null;
        const colour = sideColour(name);
        return (
          <circle
            key={name}
            data-testid="pose-label-point"
            data-name={name}
            cx={p.u}
            cy={p.v}
            r={name === current ? r * 1.4 : r}
            fill={p.visible ? colour : 'none'}
            fillOpacity={0.85}
            stroke={name === current ? '#00ff88' : colour}
            strokeWidth={r / 2.5}
            style={{ cursor: 'move' }}
            onPointerDown={(event) => {
              event.stopPropagation();
              if (event.button !== 0) return;
              (event.target as Element).setPointerCapture?.((event as ReactPointerEvent).pointerId);
              dragging.current = name;
              onSelect(name);
            }}
          />
        );
      })}
    </svg>
  );
}

export function PoseLabelView({ active = true }: { active?: boolean }) {
  const [overview, setOverview] = useState<PoseLabelOverview | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);
  const [person, setPerson] = useState<PoseLabelPerson | null>(null);
  const [personError, setPersonError] = useState<string | null>(null);
  const [points, setPoints] = useState<readonly PointLabel[]>([]);
  const [status, setStatus] = useState<PoseLabelStatus>('todo');
  const [note, setNote] = useState('');
  const [history, setHistory] = useState<(readonly PointLabel[])[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [left, setLeft] = useState<ReadonlySet<string>>(new Set());
  const [save, setSave] = useState<SaveState>({ state: 'idle' });
  const [showBox, setShowBox] = useState(true);
  const [pixelated, setPixelated] = useState(false);
  const pending = useRef<{ task: string; timer: number; run: () => void } | null>(null);
  // Keyed by content: refreshing the list after a save must not reload the person being labelled.
  const orderKey = overview?.landmarks.join('|') ?? '';
  const order = useMemo(() => (orderKey ? orderKey.split('|') : []), [orderKey]);

  const refresh = useCallback(() => {
    getPoseLabelOverview()
      .then((o) => {
        setOverview(o);
        setListError(null);
        setChosen((c) => c ?? o.tasks.find((t) => t.status === 'todo')?.task.id ?? o.tasks[0]?.task.id ?? null);
      })
      .catch((err) => setListError(message(err)));
  }, []);

  useEffect(() => {
    if (active && overview === null) refresh();
  }, [active, overview, refresh]);

  useEffect(() => {
    if (chosen === null) return;
    const controller = new AbortController();
    setPerson(null);
    getPoseLabelPerson(chosen, controller.signal)
      .then((p) => {
        setPerson(p);
        setPersonError(null);
        setPoints(p.labels.points);
        setStatus(p.labels.status);
        setNote(p.labels.note);
        setHistory([]);
        setSave({ state: 'idle' });
        const placed = new Set(p.labels.points.map((q) => q.name));
        // Once a person is finished, what was left out was left out on purpose.
        setLeft(p.labels.status === 'todo' ? new Set() : new Set(order.filter((n) => !placed.has(n))));
        setCurrent(order.find((n) => !placed.has(n)) ?? order[0] ?? null);
      })
      .catch((err) => {
        if (!controller.signal.aborted) setPersonError(message(err));
      });
    return () => controller.abort();
  }, [chosen, order]);

  const persist = useCallback(
    (next: { points: readonly PointLabel[]; status: PoseLabelStatus; note: string }, now = false) => {
      if (chosen === null) return;
      const taskId = chosen;
      const before = pending.current;
      if (before !== null) {
        window.clearTimeout(before.timer);
        pending.current = null;
        // Another person's edit still waiting is saved now, not dropped.
        if (before.task !== taskId) before.run();
      }
      const run = () => {
        if (pending.current?.run === run) pending.current = null;
        setSave({ state: 'saving' });
        savePoseLabels(taskId, next)
          .then(() => {
            setSave({ state: 'saved' });
            refresh();
          })
          .catch((err) => setSave({ state: 'failed', error: message(err) }));
      };
      if (now) run();
      else pending.current = { task: taskId, timer: window.setTimeout(run, SAVE_MS), run };
    },
    [chosen, refresh],
  );

  const edit = useCallback(
    (nextPoints: readonly PointLabel[], nextCurrent: string | null) => {
      setHistory((h) => [...h.slice(-50), points]);
      setPoints(nextPoints);
      setCurrent(nextCurrent);
      persist({ points: nextPoints, status, note });
    },
    [points, persist, status, note],
  );

  const place = (u: number, v: number, hidden: boolean) => {
    if (current === null) return;
    const next = placePoint(points, order, { name: current, u, v, visible: !hidden });
    const remaining = new Set(left);
    remaining.delete(current);
    setLeft(remaining);
    edit(next, nextToLabel(order, next, current, remaining) ?? current);
  };

  const move = (name: string, u: number, v: number) => {
    const old = points.find((p) => p.name === name);
    if (!old) return;
    // Dragging updates the points in place; it is one step of history when it starts (onSelect).
    const next = placePoint(points, order, { ...old, u, v });
    setPoints(next);
    persist({ points: next, status, note });
  };

  const leaveOut = useCallback(() => {
    if (current === null) return;
    const remaining = new Set(left);
    remaining.add(current);
    setLeft(remaining);
    const next = removePoint(points, current);
    edit(next, nextToLabel(order, next, current, remaining) ?? current);
  }, [current, left, points, order, edit]);

  const toggleHidden = useCallback(() => {
    const p = points.find((q) => q.name === current);
    if (!p) return;
    edit(placePoint(points, order, { ...p, visible: !p.visible }), current);
  }, [points, current, order, edit]);

  const undo = useCallback(() => {
    if (history.length === 0) return;
    const prev = history[history.length - 1];
    setHistory(history.slice(0, -1));
    setPoints(prev);
    persist({ points: prev, status, note });
  }, [history, persist, status, note]);

  const tasks = overview?.tasks ?? [];
  const index = tasks.findIndex((t) => t.task.id === chosen);
  const goTo = useCallback(
    (step: number) => {
      if (tasks.length === 0) return;
      setChosen(tasks[(index + step + tasks.length) % tasks.length].task.id);
    },
    [tasks, index],
  );

  const finish = useCallback(
    (nextStatus: PoseLabelStatus) => {
      setStatus(nextStatus);
      persist({ points, status: nextStatus, note }, true);
      if (nextStatus !== 'todo') {
        const after = tasks.slice(index + 1).find((t) => t.status === 'todo') ?? tasks.find((t) => t.status === 'todo' && t.task.id !== chosen);
        if (after) setChosen(after.task.id);
      }
    },
    [persist, points, note, tasks, index, chosen],
  );

  useEffect(() => {
    if (!active) return;
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target)) return;
      const key = event.key;
      if ((event.ctrlKey || event.metaKey) && key.toLowerCase() === 'z') {
        event.preventDefault();
        undo();
      } else if (key === 'x' || key === 'Delete') {
        leaveOut();
      } else if (key === 'h') {
        toggleHidden();
      } else if (key === ']' || key === 'Tab') {
        event.preventDefault();
        const i = order.indexOf(current ?? order[0]);
        setCurrent(order[(i + (event.shiftKey ? order.length - 1 : 1)) % order.length]);
      } else if (key === '[') {
        const i = order.indexOf(current ?? order[0]);
        setCurrent(order[(i + order.length - 1) % order.length]);
      } else if (key === 'Enter') {
        finish('done');
      } else if (key === 'n') {
        goTo(1);
      } else if (key === 'p') {
        goTo(-1);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [active, undo, leaveOut, toggleHidden, order, current, finish, goTo]);

  const counts = useMemo(() => {
    const c = { todo: 0, done: 0, skipped: 0 };
    for (const t of tasks) c[t.status] += 1;
    return c;
  }, [tasks]);
  const at = new Map(points.map((p) => [p.name, p]));

  return (
    <section className="frame-tool" aria-label="Pose labels">
      <header className="frame-tool__header">
        <h1>Pose labels</h1>
        <p className="frame-tool__hint">
          Click each body landmark of the person in the dashed box, in the order listed. Left and right are the
          player&apos;s own. Shift-click places a hidden landmark where you judge it to be. No model&apos;s
          landmarks are shown, so the labels do not lean towards any model.
        </p>
      </header>
      <div className="frame-tool__body">
        <div className="frame-tool__main">
          {personError ? <p className="frame-tool__error">{personError}</p> : null}
          {person === null ? (
            <p className="frame-tool__hint">{chosen === null ? 'Loading the people to label…' : 'Loading…'}</p>
          ) : (
            <>
              <PoseLabelCanvas
                person={person}
                order={order}
                points={points}
                current={current}
                showBox={showBox}
                pixelated={pixelated}
                onPlace={place}
                onMove={move}
                onSelect={(name) => {
                  setHistory((h) => [...h.slice(-50), points]);
                  setCurrent(name);
                }}
              />
              <p className="frame-tool__status" aria-live="polite">
                {`${person.task.id} · ${person.task.class_name} · ${Math.round(person.task.box[3] - person.task.box[1])} px tall`}
                {person.task.crowded ? ` · crowded (${Math.round(person.task.overlap * 100)}% covered)` : ''}
                {` · ${points.length} of ${order.length} placed · ${status}`}
              </p>
              {current ? (
                <p className="pose-labels__hint">
                  <strong>{pretty(current)}</strong>
                  {`: ${LANDMARK_HINTS[current] ?? ''}`}
                </p>
              ) : null}
              <p className="frame-tool__hint">
                Keys: click place · shift-click place hidden · h toggle hidden · x leave out (can&apos;t place) · [ ] or
                Tab change landmark · ctrl-z undo · Enter done · n / p next / previous person.
              </p>
            </>
          )}
        </div>
        <aside className="frame-tool__side">
          <section className="frame-panel" aria-label="People">
            <h2>People</h2>
            {listError ? <p className="frame-tool__error">{listError}</p> : null}
            {overview ? (
              <>
                <p className="frame-panel__note">{`${counts.done} done · ${counts.skipped} skipped · ${counts.todo} to do`}</p>
                <label className="frame-panel__row">
                  Person
                  <select value={chosen ?? ''} onChange={(e) => setChosen(e.target.value)}>
                    {tasks.map((t) => (
                      <option key={t.task.id} value={t.task.id}>
                        {`${t.task.id} ${t.status === 'done' ? '✓' : t.status === 'skipped' ? '–' : ''} ${t.task.crowded ? '(crowded)' : ''}`}
                      </option>
                    ))}
                  </select>
                </label>
              </>
            ) : null}
            <label className="frame-panel__row">
              <input type="checkbox" checked={showBox} onChange={(e) => setShowBox(e.target.checked)} />
              Detection box
            </label>
            <label className="frame-panel__row">
              <input type="checkbox" checked={pixelated} onChange={(e) => setPixelated(e.target.checked)} />
              Show pixels (no smoothing)
            </label>
          </section>
          {person ? (
            <section className="frame-panel" aria-label="Landmarks">
              <h2>Landmarks</h2>
              <ol className="pose-labels__list">
                {order.map((name) => {
                  const p = at.get(name);
                  const state = p ? (p.visible ? 'visible' : 'hidden') : left.has(name) ? 'left out' : '';
                  return (
                    <li key={name}>
                      <button
                        type="button"
                        aria-pressed={name === current}
                        className="pose-labels__landmark"
                        onClick={() => setCurrent(name)}
                      >
                        <span className="pose-labels__dot" style={{ background: sideColour(name) }} />
                        {pretty(name)}
                        <span className="pose-labels__state">{state}</span>
                      </button>
                    </li>
                  );
                })}
              </ol>
              <label className="frame-panel__row">
                Note
                <input
                  type="text"
                  value={note}
                  maxLength={500}
                  onChange={(e) => {
                    setNote(e.target.value);
                    persist({ points, status, note: e.target.value });
                  }}
                />
              </label>
              <div className="playback__buttons" role="group" aria-label="Finish this person">
                <button type="button" onClick={() => finish('done')} disabled={points.length === 0}>
                  Done
                </button>
                <button type="button" onClick={() => finish('skipped')}>
                  Skip person
                </button>
                {status !== 'todo' ? (
                  <button type="button" onClick={() => finish('todo')}>
                    Reopen
                  </button>
                ) : null}
              </div>
              <p className="frame-panel__note" aria-live="polite">
                {save.state === 'saving' ? 'Saving…' : save.state === 'saved' ? 'Saved.' : ''}
              </p>
              {save.state === 'failed' ? <p className="frame-tool__error">{`Not saved: ${save.error}`}</p> : null}
            </section>
          ) : null}
        </aside>
      </div>
    </section>
  );
}
