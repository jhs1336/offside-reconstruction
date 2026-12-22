/**
 * A frame of the video with whatever is drawn on it: zoom with the wheel,
 * drag to pan, click to pick. Drawings are in the frame's own pixels; tags
 * (numbers, distances) are placed over them and keep their size.
 */
import { useCallback, useEffect, useImperativeHandle, useRef, useState, type PointerEvent, type ReactNode, type Ref } from 'react';
import type { P2 } from '../pitch';
import { IconButton } from '../ui/controls';

const MOST = 12;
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
  /** A tool takes the pointer: `click` a spot, or `drag` along a line. */
  readonly tool?: 'click' | 'drag' | null;
  readonly hint?: ReactNode;
  readonly onClick?: (at: P2) => void;
  readonly onLine?: (from: P2, to: P2) => void;
  readonly onMove?: (at: P2 | null) => void;
  /** More buttons beside the zoom. */
  readonly bar?: ReactNode;
  /** In a small window: no bar. */
  readonly small?: boolean;
  readonly ref?: Ref<PictureHandle>;
}

export function Picture({ src, label, width: W, height: H, draw, tags, tool = null, hint, onClick, onLine, onMove, bar, small = false, ref }: PictureProps) {
  const root = useRef<HTMLDivElement>(null);
  const [[w, h], setSize] = useState([0, 0]);
  const whole: Look = { zoom: 1, x: W / 2, y: H / 2 };
  const [look, setLook] = useState<Look>(whole);
  const [draft, setDraft] = useState<readonly [P2, P2] | null>(null);
  const [panning, setPanning] = useState(false);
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
  }), [h, fit]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === '0' && !e.ctrlKey && !e.metaKey && !(e.target as Element).closest?.('input, select, textarea')) setLook({ zoom: 1, x: W / 2, y: H / 2 });
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [W, H]);

  const zoomBy = (by: number) => setLook((l) => clamped({ ...clamped(l), zoom: clamped(l).zoom * by }));
  const press = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || (e.target as Element).closest('button, .bar')) return;
    const el = e.currentTarget;
    const start = toFrame(e);
    const from = { x: e.clientX, y: e.clientY, look: clamped(look) };
    let moved = false;
    el.setPointerCapture(e.pointerId);
    const done = () => {
      el.onpointermove = el.onpointerup = el.onpointercancel = null;
      setDraft(null);
      setPanning(false);
    };
    el.onpointermove = (p) => {
      moved ||= Math.hypot(p.clientX - from.x, p.clientY - from.y) > 4;
      if (!moved) return;
      if (tool === 'drag') setDraft([start, toFrame(p)]);
      else {
        // Panning also works with a tool that clicks: a precise click needs zooming in and moving about.
        setPanning(true);
        setLook(clamped({ ...from.look, x: from.look.x - (p.clientX - from.x) / s, y: from.look.y - (p.clientY - from.y) / s }));
      }
    };
    el.onpointercancel = done;
    el.onpointerup = (p) => {
      done();
      const end = toFrame(p);
      if (tool === 'drag') {
        if (Math.hypot(end[0] - start[0], end[1] - start[1]) > W * 0.012) onLine?.(start, end);
      } else if (!moved && inFrame(start)) onClick?.(start);
    };
  };
  const roomy = w > 380 && !small;

  return (
    <div
      ref={root}
      className="picture"
      data-tool={tool ?? undefined}
      data-panning={panning || undefined}
      data-zoomed={zoom > 1.01 || undefined}
      data-short={h < 420 || undefined}
      onPointerDown={press}
      onPointerMove={(e) => {
        const at = toFrame(e);
        onMove?.(inFrame(at) ? at : null);
      }}
      onPointerLeave={() => onMove?.(null)}
      onDoubleClick={(e) => { if (tool === null && !(e.target as Element).closest('button, .bar')) setLook(whole); }}
    >
      {w > 0 ? (
        <svg width={w} height={h} viewBox={`${cx - w / (2 * s)} ${cy - h / (2 * s)} ${w / s} ${h / s}`} role="img" aria-label={label}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
            {src !== null ? <image href={src} width={W} height={H} style={{ imageRendering: s > 6 ? 'pixelated' : 'auto' }} /> : null}
            {draw?.(1 / s)}
            {draft ? <line x1={draft[0][0]} y1={draft[0][1]} x2={draft[1][0]} y2={draft[1][1]} stroke="#7ee0a1" strokeWidth={2.5 / s} strokeLinecap="round" /> : null}
          </svg>
        </svg>
      ) : null}
      {src === null ? <p className="picture__wait">Loading the frame</p> : null}
      {w > 0 ? tags?.(toScreen, [w, h]) : null}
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
