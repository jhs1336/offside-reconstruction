/**
 * A frame of the video with whatever is drawn on it: zoom with the wheel,
 * drag to pan, click to pick. Drawings are in the frame's own pixels; tags
 * (numbers, distances) are placed over them and keep their size.
 */
import { useCallback, useEffect, useImperativeHandle, useRef, useState, type PointerEvent, type ReactNode, type Ref } from 'react';
import type { P2 } from '../pitch';
import { IconButton } from '../ui/controls';

const MOST = 12;
/** How near (screen px) counts as on something. */
const REACH = 11;
interface Look {
  readonly zoom: number;
  readonly x: number;
  readonly y: number;
}
export interface FrameBox {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}
export interface PictureHandle {
  readonly zoomTo: (box: FrameBox) => void;
  /** Where the whole frame lies on screen (in the window's pixels), however it is zoomed. */
  readonly place: () => { readonly x: number; readonly y: number; readonly width: number; readonly height: number } | null;
}
/** Something on the picture taken hold of: it follows the pointer from where it was. */
export interface Grab {
  readonly at: P2;
  /** `first`: the first move of this drag. */
  readonly move: (to: P2, first: boolean) => void;
}
/** From frame pixels to this picture's own. */
export type ToScreen = (x: number, y: number) => P2;

export interface PictureProps {
  readonly src: string | null;
  readonly label: string;
  readonly width: number;
  readonly height: number;
  /** Drawn over the frame, in its pixels; `u` is one screen pixel in them. */
  readonly draw?: (u: number) => ReactNode;
  /** Placed over the picture, in screen pixels. */
  readonly tags?: (at: ToScreen, size: P2) => ReactNode;
  /** A tool takes the pointer: `click` a spot, or `drag` along a line (or click its two ends). */
  readonly tool?: 'click' | 'drag' | null;
  /** What the tool is for now: a line half drawn is dropped when it changes. */
  readonly toolKey?: string;
  /** Exact placing: the spot under the pointer is shown enlarged. */
  readonly precise?: boolean;
  /** What can be taken hold of at a spot, `reach` frame pixels round it. */
  readonly grab?: (at: P2, reach: number) => Grab | null;
  /** What the pointer is on: something to take `hold` of, or to `take` with a click. */
  readonly over?: 'hold' | 'take' | null;
  readonly hint?: ReactNode;
  readonly onClick?: (at: P2, reach: number) => void;
  readonly onLine?: (from: P2, to: P2) => void;
  readonly onMove?: (at: P2 | null, reach: number) => void;
  /** More buttons beside the zoom. */
  readonly bar?: ReactNode;
  /** In a small window: no bar. */
  readonly small?: boolean;
  readonly ref?: Ref<PictureHandle>;
}

export function Picture({ src, label, width: W, height: H, draw, tags, tool = null, toolKey = '', precise = false, grab, over = null, hint, onClick, onLine, onMove, bar, small = false, ref }: PictureProps) {
  const root = useRef<HTMLDivElement>(null);
  const [[w, h], setSize] = useState([0, 0]);
  const whole: Look = { zoom: 1, x: W / 2, y: H / 2 };
  const [look, setLook] = useState<Look>(whole);
  const [draft, setDraft] = useState<readonly [P2, P2] | null>(null);
  const [panning, setPanning] = useState(false);
  /** The first end of a line whose second one is still to be clicked. */
  const [begun, setBegun] = useState<{ readonly key: string; readonly at: P2 } | null>(null);
  const first = tool === 'drag' && begun?.key === toolKey ? begun.at : null;
  /** Where the pointer is, while something is being placed; `held`: something taken hold of. */
  const [pointer, setPointer] = useState<{ readonly at: P2; readonly held: boolean } | null>(null);
  const fit = Math.min(w / W, h / H) || 1;

  const clamped = useCallback((l: Look): Look => {
    const zoom = Math.min(MOST, Math.max(1, l.zoom));
    const [halfW, halfH] = [w / (2 * fit * zoom), h / (2 * fit * zoom)];
    const keep = (v: number, half: number, all: number) => (2 * half >= all ? all / 2 : Math.min(all - half, Math.max(half, v)));
    return { zoom, x: keep(l.x, halfW, W), y: keep(l.y, halfH, H) };
  }, [w, h, fit, W, H]);
  const { zoom, x: cx, y: cy } = clamped(look);
  const s = fit * zoom;
  const toScreen: ToScreen = (x, y) => [w / 2 + (x - cx) * s, h / 2 + (y - cy) * s];
  const toFrame = (e: { readonly clientX: number; readonly clientY: number }): P2 => {
    const r = root.current!.getBoundingClientRect();
    return [cx + (e.clientX - r.left - w / 2) / s, cy + (e.clientY - r.top - h / 2) / s];
  };
  const inFrame = ([x, y]: P2) => x >= 0 && y >= 0 && x <= W && y <= H;

  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => setSize([entry.contentRect.width, entry.contentRect.height]));
    watch.observe(root.current!);
    return () => watch.disconnect();
  }, []);
  // The wheel zooms where the pointer is. React's own wheel listener could not stop the page scrolling.
  useEffect(() => {
    const el = root.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const [dx, dy] = [e.clientX - r.left - w / 2, e.clientY - r.top - h / 2];
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      setLook((before) => {
        const l = clamped(before);
        const next = Math.min(MOST, Math.max(1, l.zoom * Math.exp(-delta * 0.0016)));
        const by = 1 / (fit * l.zoom) - 1 / (fit * next);
        return clamped({ zoom: next, x: l.x + dx * by, y: l.y + dy * by });
      });
    };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [w, h, fit, clamped]);
  useImperativeHandle(ref, () => ({
    zoomTo: (b) => setLook({ zoom: Math.min(MOST, (h * 0.42) / (b.h * fit)), x: b.x + b.w / 2, y: b.y + b.h / 2 }),
    place: () => {
      const r = root.current?.getBoundingClientRect();
      return !r || w === 0 ? null : { x: r.x + w / 2 - cx * s, y: r.y + h / 2 - cy * s, width: W * s, height: H * s };
    },
  }), [w, h, fit, cx, cy, s, W, H]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === '0' && !e.ctrlKey && !e.metaKey && !(e.target as Element).closest?.('input, select, textarea')) setLook({ zoom: 1, x: W / 2, y: H / 2 });
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [W, H]);

  // Esc drops a line half drawn before it puts the tool down.
  useEffect(() => {
    if (first === null) return;
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopImmediatePropagation();
      setBegun(null);
    };
    document.addEventListener('keydown', key, true);
    return () => document.removeEventListener('keydown', key, true);
  }, [first]);

  /** What a pointer reaches, in frame pixels. */
  const reach = REACH / s;
  const zoomBy = (by: number) => setLook((l) => clamped({ ...clamped(l), zoom: clamped(l).zoom * by }));
  const press = (e: PointerEvent<HTMLDivElement>) => {
    // The middle button always pans: a line needs the left one.
    const middle = e.button === 1;
    if ((e.button !== 0 && !middle) || (e.target as Element).closest('button, .bar')) return;
    const el = e.currentTarget;
    const start = toFrame(e);
    const from = { x: e.clientX, y: e.clientY, look: clamped(look) };
    let moved = false;
    const held = middle || tool === 'drag' ? null : (grab?.(start, reach) ?? null);
    const drawing = tool === 'drag' && !middle && first === null;
    el.setPointerCapture(e.pointerId);
    const done = () => {
      el.onpointermove = el.onpointerup = el.onpointercancel = null;
      setDraft(null);
      setPanning(false);
      setPointer((q) => (q === null ? null : { ...q, held: false }));
    };
    el.onpointermove = (p) => {
      const began = !moved;
      moved ||= Math.hypot(p.clientX - from.x, p.clientY - from.y) > (held ? 2 : 4);
      if (!moved) return;
      if (drawing) setDraft([start, toFrame(p)]);
      else if (held !== null) {
        const [x, y] = toFrame(p);
        const to: P2 = [Math.min(W, Math.max(0, held.at[0] + x - start[0])), Math.min(H, Math.max(0, held.at[1] + y - start[1]))];
        held.move(to, began);
        setPointer({ at: to, held: true });
      } else {
        // Panning also works with a tool that clicks: a precise click needs zooming in and moving about.
        setPanning(true);
        setLook(clamped({ ...from.look, x: from.look.x - (p.clientX - from.x) / s, y: from.look.y - (p.clientY - from.y) / s }));
      }
    };
    el.onpointercancel = done;
    el.onpointerup = (p) => {
      done();
      const end = toFrame(p);
      if (middle) return;
      const line = (a: P2, b: P2) => {
        if (Math.hypot(b[0] - a[0], b[1] - a[1]) <= W * 0.012) return false;
        onLine?.(a, b);
        return true;
      };
      if (drawing && moved) line(start, end);
      else if (moved || !inFrame(start)) return;
      else if (tool !== 'drag') onClick?.(start, reach);
      else if (first === null) setBegun({ key: toolKey, at: start });
      else if (line(first, start)) setBegun(null);
    };
  };
  const roomy = w > 380 && !small;
  // Along a line: on past its ends, faintly, as a painted one can be followed much further than it is drawn.
  const along = draft ?? (first !== null && pointer !== null ? ([first, pointer.at] as const) : null);
  const beyond = along === null ? null : past(along[0], along[1], W + H);
  const close = precise && !small && !panning && pointer !== null ? (draft?.[1] ?? pointer.at) : null;

  return (
    <div
      ref={root}
      className="picture"
      data-tool={tool ?? undefined}
      data-over={over ?? undefined}
      data-held={pointer?.held || undefined}
      data-panning={panning || undefined}
      data-zoomed={zoom > 1.01 || undefined}
      data-short={h < 420 || undefined}
      onPointerDown={press}
      onMouseDown={(e) => { if (e.button === 1) e.preventDefault(); }}
      onPointerMove={(e) => {
        const at = toFrame(e);
        const over = inFrame(at) && !(e.target as Element).closest('.bar');
        onMove?.(over ? at : null, reach);
        if (tool !== null) setPointer(over ? { at, held: false } : null);
        else if (pointer !== null && !pointer.held) setPointer(null);
      }}
      onPointerLeave={() => {
        onMove?.(null, reach);
        setPointer((q) => (q?.held ? q : null));
      }}
      onDoubleClick={(e) => { if (tool === null && !(e.target as Element).closest('button, .bar')) setLook(whole); }}
    >
      {w > 0 ? (
        <svg width={w} height={h} viewBox={`${cx - w / (2 * s)} ${cy - h / (2 * s)} ${w / s} ${h / s}`} role="img" aria-label={label}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
            {src !== null ? <image href={src} width={W} height={H} style={{ imageRendering: s > 6 ? 'pixelated' : 'auto' }} /> : null}
            {draw?.(1 / s)}
            {along && beyond ? (
              <g stroke="#7ee0a1" strokeLinecap="round">
                <line x1={beyond[0][0]} y1={beyond[0][1]} x2={beyond[1][0]} y2={beyond[1][1]} strokeWidth={1 / s} strokeOpacity={0.7} strokeDasharray={`${4 / s} ${5 / s}`} />
                <line x1={along[0][0]} y1={along[0][1]} x2={along[1][0]} y2={along[1][1]} strokeWidth={2.5 / s} />
                <circle cx={along[0][0]} cy={along[0][1]} r={4 / s} fill="#7ee0a1" stroke="none" />
              </g>
            ) : null}
          </svg>
        </svg>
      ) : null}
      {src === null ? <p className="picture__wait">Loading the frame</p> : null}
      {w > 0 ? tags?.(toScreen, [w, h]) : null}
      {close !== null ? <Loupe src={src} width={W} height={H} at={close} scale={s} screen={toScreen(...close)} room={[w, h]} draw={draw} /> : null}
      {hint ? <p className="hint">{hint}</p> : null}
      {roomy ? (
        <div className="bar picture__bar">
          {bar}
          <IconButton icon="minus" label="Zoom out" disabled={zoom <= 1.01} onClick={() => zoomBy(1 / 1.5)} />
          <button type="button" className="zoom" data-tip="Show the whole frame" data-keys="0" onClick={() => setLook(whole)}>{Math.round(zoom * 100)}%</button>
          <IconButton icon="plus" label="Zoom in" tip="Zoom in, or use the wheel" disabled={zoom >= MOST} onClick={() => zoomBy(1.5)} />
        </div>
      ) : null}
    </div>
  );
}

/** A line carried on past both its ends. */
function past(a: P2, b: P2, by: number): readonly [P2, P2] | null {
  const size = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (size === 0) return null;
  const [x, y] = [((b[0] - a[0]) / size) * by, ((b[1] - a[1]) / size) * by];
  return [[a[0] - x, a[1] - y], [b[0] + x, b[1] + y]];
}

const LOUPE = 136;
/** The spot being placed, enlarged beside the pointer, with what is drawn there. */
function Loupe({ src, width, height, at, scale, screen, room, draw }: {
  readonly src: string | null;
  readonly width: number;
  readonly height: number;
  readonly at: P2;
  /** Screen pixels to a frame pixel in the picture itself. */
  readonly scale: number;
  readonly screen: P2;
  readonly room: P2;
  readonly draw?: (u: number) => ReactNode;
}) {
  const by = Math.min(24, Math.max(5, scale * 4));
  const half = LOUPE / 2 / by;
  const left = screen[0] + 26 + LOUPE > room[0] ? screen[0] - 26 - LOUPE : screen[0] + 26;
  const top = Math.min(room[1] - LOUPE - 8, Math.max(8, screen[1] - 26 - LOUPE < 8 ? screen[1] + 26 : screen[1] - 26 - LOUPE));
  return (
    <svg className="loupe" style={{ left, top }} width={LOUPE} height={LOUPE} viewBox={`${at[0] - half} ${at[1] - half} ${2 * half} ${2 * half}`} aria-hidden="true">
      {src !== null ? <image href={src} width={width} height={height} style={{ imageRendering: 'pixelated' }} /> : null}
      <g opacity={0.75}>{draw?.(1 / by)}</g>
      <path d={`M${at[0] - half} ${at[1]}H${at[0] - 5 / by}M${at[0] + 5 / by} ${at[1]}H${at[0] + half}M${at[0]} ${at[1] - half}V${at[1] - 5 / by}M${at[0]} ${at[1] + 5 / by}V${at[1] + half}`} stroke="#fff" strokeOpacity={0.8} strokeWidth={1 / by} />
    </svg>
  );
}

/** Part of a frame, enlarged. */
export function CloseUp({ src, width: W, height: H, around, ratio = 1.75, label, draw }: {
  readonly src: string | null;
  readonly width: number;
  readonly height: number;
  /** Its middle and its width, in frame pixels. */
  readonly around: readonly [number, number, number];
  readonly ratio?: number;
  readonly label: string;
  readonly draw?: (u: number) => ReactNode;
}) {
  const across = Math.min(around[2], W);
  const down = Math.min(across / ratio, H);
  const x = Math.min(W - across, Math.max(0, around[0] - across / 2));
  const y = Math.min(H - down, Math.max(0, around[1] - down / 2));
  return (
    <svg className="closeup" viewBox={`${x} ${y} ${across} ${down}`} style={{ aspectRatio: ratio }} role="img" aria-label={label}>
      {src !== null ? <image href={src} width={W} height={H} /> : null}
      {draw?.(across / 272)}
    </svg>
  );
}
