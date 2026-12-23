/**
 * Marking the body landmarks of players by hand: what the 2D pose models are
 * scored on. No model's landmarks are shown, so that the labels do not lean
 * towards any of them.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getPoseLabelOverview, getPoseLabelPerson, LABEL_BONES, LANDMARK_HINTS, nextToLabel, placePoint, pretty, removePoint, savePoseLabels, viewRegion,
  type PointLabel, type PoseLabelPerson, type PoseLabelStatus,
} from '../../../labels/pose-labels-api';
import { incidentFrameUrl } from '../../../video/incidents-api';
import { messageOf } from '../../format';
import { Button, Check, Facts, IconButton, Section, Select } from '../../ui/controls';
import { sideColour } from '../colours';
import { Problem } from '../ui';
import { useRead } from '../use-read';
import { useKeys } from './use-keys';

const SAVE_MS = 600;
const STEPS_BACK = 50;
type Saving = { readonly state: 'idle' | 'saving' | 'saved' } | { readonly state: 'failed'; readonly error: string };
interface Said {
  readonly points: readonly PointLabel[];
  readonly status: PoseLabelStatus;
  readonly note: string;
}

function useSize(url: string): { readonly width: number; readonly height: number } | null {
  const [size, setSize] = useState<{ readonly url: string; readonly width: number; readonly height: number } | null>(null);
  useEffect(() => {
    const image = new Image();
    let live = true;
    image.onload = () => { if (live) setSize({ url, width: image.naturalWidth, height: image.naturalHeight }); };
    image.src = url;
    return () => { live = false; };
  }, [url]);
  return size?.url === url ? size : null;
}

/** One person, enlarged: a click places the landmark in hand, and one that is placed can be dragged. */
function Canvas({ person, order, points, current, box, pixels, onPlace, onTake, onMove }: {
  readonly person: PoseLabelPerson;
  readonly order: readonly string[];
  readonly points: readonly PointLabel[];
  readonly current: string | null;
  readonly box: boolean;
  readonly pixels: boolean;
  readonly onPlace: (u: number, v: number, hidden: boolean) => void;
  readonly onTake: (name: string) => void;
  readonly onMove: (name: string, u: number, v: number) => void;
}) {
  const url = incidentFrameUrl(person.task.incident_id);
  const size = useSize(url);
  const svg = useRef<SVGSVGElement>(null);
  const taken = useRef<string | null>(null);
  const region = viewRegion(person.task.box);
  const r = region.h / 160;
  const spot = (e: { readonly clientX: number; readonly clientY: number }) => {
    const m = svg.current?.getScreenCTM();
    if (!m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return [Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10] as const;
  };
  const at = new Map(points.map((p) => [p.name, p]));
  const [x0, y0, x1, y1] = person.task.box;
  const release = () => { taken.current = null; };
  return (
    <svg ref={svg} width="100%" height="100%" style={{ cursor: 'crosshair', touchAction: 'none' }} viewBox={`${region.x} ${region.y} ${region.w} ${region.h}`} role="img" aria-label={`Person ${person.task.id}`}
      onPointerDown={(e) => {
        const p = e.button === 0 && taken.current === null ? spot(e) : null;
        if (p) onPlace(p[0], p[1], e.shiftKey);
      }}
      onPointerMove={(e) => {
        const p = taken.current === null ? null : spot(e);
        if (p) onMove(taken.current!, p[0], p[1]);
      }}
      onPointerUp={release} onPointerLeave={release}>
      {size ? <image href={url} width={size.width} height={size.height} style={{ imageRendering: pixels ? 'pixelated' : 'auto' }} /> : null}
      {box ? <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="#7ee0a1" strokeOpacity={0.6} strokeWidth={r / 4} strokeDasharray={`${r} ${r}`} /> : null}
      {LABEL_BONES.map(([a, b]) => {
        const [p, q] = [at.get(a), at.get(b)];
        return p && q ? <line key={a + b} x1={p.u} y1={p.v} x2={q.u} y2={q.v} stroke={sideColour(a === 'neck' || a === 'head_top' ? b : a)} strokeOpacity={0.6} strokeWidth={r / 3} /> : null;
      })}
      {order.map((name) => {
        const p = at.get(name);
        if (!p) return null;
        const colour = sideColour(name);
        return (
          <circle key={name} cx={p.u} cy={p.v} r={name === current ? 1.4 * r : r} fill={p.visible ? colour : 'transparent'} fillOpacity={0.85} stroke={name === current ? '#7ee0a1' : colour} strokeWidth={r / 2.5} style={{ cursor: 'move' }}
            onPointerDown={(e) => {
              e.stopPropagation();
              if (e.button !== 0) return;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              taken.current = name;
              onTake(name);
            }} />
        );
      })}
    </svg>
  );
}

function Person({ person, order, active, box, pixels, onSaved, onStep, onFinished }: {
  readonly person: PoseLabelPerson;
  readonly order: readonly string[];
  readonly active: boolean;
  readonly box: boolean;
  readonly pixels: boolean;
  readonly onSaved: () => void;
  readonly onStep: (by: 1 | -1) => void;
  /** Done with them: on to the next. */
  readonly onFinished: () => void;
}) {
  const { task, labels } = person;
  const [said, setSaid] = useState<Said>({ points: labels.points, status: labels.status, note: labels.note });
  const [past, setPast] = useState<readonly (readonly PointLabel[])[]>([]);
  const placed = new Set(said.points.map((p) => p.name));
  // Once somebody is finished, what was left out was left out on purpose.
  const [left, setLeft] = useState<ReadonlySet<string>>(() => (labels.status === 'todo' ? new Set() : new Set(order.filter((n) => !placed.has(n)))));
  const [current, setCurrent] = useState(() => order.find((n) => !placed.has(n)) ?? order[0]);
  const [saving, setSaving] = useState<Saving>({ state: 'idle' });

  /** What is not sent yet; it is sent when this person is left, too. */
  const waiting = useRef<{ readonly timer: number; readonly send: () => void } | null>(null);
  const save = useCallback((next: Said, now = false) => {
    setSaid(next);
    window.clearTimeout(waiting.current?.timer);
    const send = () => {
      waiting.current = null;
      setSaving({ state: 'saving' });
      savePoseLabels(task.id, next).then(() => {
        setSaving({ state: 'saved' });
        onSaved();
      }, (err: unknown) => setSaving({ state: 'failed', error: messageOf(err) }));
    };
    if (now) send();
    else waiting.current = { send, timer: window.setTimeout(send, SAVE_MS) };
  }, [task.id, onSaved]);
  useEffect(() => () => {
    if (waiting.current === null) return;
    window.clearTimeout(waiting.current.timer);
    waiting.current.send();
  }, []);

  const remember = () => setPast((h) => [...h.slice(-STEPS_BACK), said.points]);
  const change = (points: readonly PointLabel[], to: string) => {
    remember();
    setCurrent(to);
    save({ ...said, points });
  };
  const place = (u: number, v: number, hidden: boolean) => {
    const points = placePoint(said.points, order, { name: current, u, v, visible: !hidden });
    const rest = new Set(left);
    rest.delete(current);
    setLeft(rest);
    change(points, nextToLabel(order, points, current, rest) ?? current);
  };
  const leaveOut = () => {
    const rest = new Set(left).add(current);
    setLeft(rest);
    const points = removePoint(said.points, current);
    change(points, nextToLabel(order, points, current, rest) ?? current);
  };
  const flip = () => {
    const p = said.points.find((q) => q.name === current);
    if (p) change(placePoint(said.points, order, { ...p, visible: !p.visible }), current);
  };
  const undo = () => {
    const before = past.at(-1);
    if (before === undefined) return;
    setPast(past.slice(0, -1));
    save({ ...said, points: before });
  };
  const step = (by: number) => setCurrent(order[(order.indexOf(current) + by + order.length) % order.length]);
  const finish = (status: PoseLabelStatus) => {
    save({ ...said, status }, true);
    if (status !== 'todo') onFinished();
  };
  useKeys(active, (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') undo();
    else if (e.ctrlKey || e.metaKey || e.altKey) return false;
    else if (e.key === 'x' || e.key === 'Delete') leaveOut();
    else if (e.key === 'h') flip();
    else if (e.key === ']') step(1);
    else if (e.key === '[') step(-1);
    else if (e.key === 'Enter' && !(e.target instanceof HTMLButtonElement)) finish('done');
    else if (e.key === 'n') onStep(1);
    else if (e.key === 'p') onStep(-1);
    else return false;
    return true;
  });

  const at = new Map(said.points.map((p) => [p.name, p]));
  return (
    <>
      <div className="dev-label__picture">
        <div className="pictures">
          <Canvas person={person} order={order} points={said.points} current={current} box={box} pixels={pixels} onPlace={place}
            onTake={(name) => { remember(); setCurrent(name); }}
            onMove={(name, u, v) => { const p = said.points.find((q) => q.name === name); if (p) save({ ...said, points: placePoint(said.points, order, { ...p, u, v }) }); }} />
          <p className="hint"><b>{pretty(current)}</b>{LANDMARK_HINTS[current] ?? ''}</p>
        </div>
        <footer className="frames"><div>
          <IconButton icon="undo" label="Undo" keys="Ctrl Z" disabled={past.length === 0} onClick={undo} />
          <Button kind="quiet" onClick={leaveOut}>Leave this one out</Button>
          <Button kind="quiet" disabled={!at.has(current)} onClick={flip}>{at.get(current)?.visible === false ? 'It can be seen' : 'It is hidden'}</Button>
          <span style={{ marginLeft: 'auto' }}>{task.class_name}, {Math.round(task.box[3] - task.box[1])} px tall{task.crowded ? `, ${Math.round(task.overlap * 100)}% covered` : ''}</span>
        </div></footer>
      </div>
      <aside>
        <Section title={task.id} aside={<span className="note">{saving.state === 'saving' ? 'Saving' : saving.state === 'saved' ? 'Saved' : ''}</span>}>
          <p className="note">Left and right are the player’s own. Click with Shift to place a landmark that is hidden where you judge it to be.</p>
          <div className="actions">
            <Button kind="main" disabled={said.points.length === 0} onClick={() => finish('done')}>Done</Button>
            <Button onClick={() => finish('skipped')}>Skip them</Button>
            {said.status !== 'todo' ? <Button onClick={() => finish('todo')}>Open again</Button> : null}
          </div>
          {saving.state === 'failed' ? <Problem text={`Not saved: ${saving.error}`} /> : null}
        </Section>
        <Section title="Landmarks" aside={<span className="count">{said.points.length} of {order.length}</span>}>
          <ul className="rows">{order.map((name) => {
            const p = at.get(name);
            return <li key={name}><button type="button" className="row" aria-pressed={name === current} onClick={() => setCurrent(name)}><i className="dev-swatch" style={{ margin: 0, background: sideColour(name) }} /><span>{pretty(name)}</span><small>{p ? (p.visible ? 'seen' : 'hidden') : left.has(name) ? 'left out' : ''}</small></button></li>;
          })}</ul>
        </Section>
        <Section title="Note"><input className="field" aria-label="Note about them" maxLength={500} value={said.note} onChange={(e) => save({ ...said, note: e.target.value })} /></Section>
        <Section title="Keys"><Facts rows={[['Click', 'place'], ['Shift click', 'place, hidden'], ['H, X', 'hidden or not, leave out'], ['[ ]', 'another landmark'], ['Enter', 'done'], ['N, P', 'next, previous person']]} /></Section>
      </aside>
    </>
  );
}

export function PoseLabels({ active }: { readonly active: boolean }) {
  const overview = useRead(active ? 'poses' : null, getPoseLabelOverview);
  const [picked, setPicked] = useState<string | null>(null);
  const [box, setBox] = useState(true);
  const [pixels, setPixels] = useState(false);
  const tasks = overview.data?.tasks ?? [];
  const next = tasks.find((t) => t.status === 'todo')?.task.id ?? tasks[0]?.task.id ?? null;
  // The first one still to do, and from then on whoever was opened: saving them does not move on by itself.
  if (picked === null && next !== null) setPicked(next);
  const person = useRead(picked, (signal) => getPoseLabelPerson(picked!, signal));
  const i = tasks.findIndex((t) => t.task.id === picked);
  const count = (status: PoseLabelStatus) => tasks.filter((t) => t.status === status).length;
  const { again } = overview;
  return (
    <div className="dev-label" style={{ gridTemplateColumns: '240px minmax(0, 1fr) 300px' }}>
      <aside style={{ border: 0, borderRight: '1px solid var(--edge)' }}>
        <Section title="Person">
          <Select label="Person" value={picked ?? ''} onChange={setPicked} options={tasks.map((t) => [t.task.id, `${t.task.id}${t.status === 'todo' ? '' : t.status === 'done' ? ', done' : ', skipped'}${t.task.crowded ? ', crowded' : ''}`] as const)} />
          {tasks.length > 0 ? <p className="note">{count('done')} done, {count('skipped')} skipped, {count('todo')} to do.</p> : null}
          <Problem text={overview.error ?? person.error} />
          <Check label="Their box" on={box} onChange={setBox} />
          <Check label="Bare pixels" on={pixels} onChange={setPixels} />
        </Section>
      </aside>
      {person.data !== null && overview.data !== null ? (
        <Person key={person.data.task.id} person={person.data} order={overview.data.landmarks} active={active} box={box} pixels={pixels} onSaved={again}
          onStep={(by) => setPicked(tasks[(i + by + tasks.length) % tasks.length].task.id)}
          onFinished={() => { const after = [...tasks.slice(i + 1), ...tasks.slice(0, i)].find((t) => t.status === 'todo'); if (after) setPicked(after.task.id); }} />
      ) : <div className="pictures"><p className="picture__wait">{overview.error === null ? 'Opening' : ''}</p></div>}
    </div>
  );
}
