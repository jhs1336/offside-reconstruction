import {
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react';
import {
  IDENTITY,
  MAX_SCALE,
  MIN_SCALE,
  PIXELATED_SCALE,
  panBy,
  zoomAt,
  type ViewTransform,
} from './zoom';
import { viewportToSource } from './annotations';

/** A point drawn on the frame, in original-video pixel coordinates. */
export interface ViewportMarker {
  readonly id: string;
  readonly label: string;
  readonly x: number;
  readonly y: number;
  /** `active` highlights the marker; `rejected` shows it as an outlier. */
  readonly tone?: 'active' | 'rejected';
}

/** A press that moves less than this is a click, not a drag. */
const CLICK_SLOP_PX = 4;

const WHEEL_SENSITIVITY = 0.0015;
const LINE_HEIGHT_PX = 16;
const BUTTON_FACTOR = 1.5;

interface FrameViewportProps {
  /** URL of an image that has already finished loading, or null. */
  readonly src: string | null;
  /** Stored frame size; the viewport keeps this aspect ratio. */
  readonly width: number;
  readonly height: number;
  readonly alt: string;
  /** Points to draw over the frame. */
  readonly markers?: readonly ViewportMarker[];
  /** When set, a click reports the original-video pixel under the cursor. */
  readonly onPick?: (point: { x: number; y: number }) => void;
  /** When set, reports the original-video pixel under the cursor as it moves, and null when it leaves. */
  readonly onHover?: (point: { x: number; y: number } | null) => void;
  /**
   * When set with `onPick`, only points it accepts are click targets: the
   * cursor becomes a pointer over them and stays an arrow elsewhere. Without
   * it, a pick anywhere places a point and the cursor stays an arrow.
   */
  readonly isClickable?: (point: { x: number; y: number }) => boolean;
  /**
   * Drawn over the frame with the same zoom and pan, below the markers.
   * Use an SVG with `viewBox="0 0 width height"` to draw in source pixels.
   */
  readonly overlay?: ReactNode;
}

/**
 * Shows one frame with wheel/button zoom and drag-to-pan.
 * Double-click resets the zoom. Remount (change `key`) to reset per video.
 */
export function FrameViewport({
  src,
  width,
  height,
  alt,
  markers,
  onPick,
  onHover,
  isClickable,
  overlay,
}: FrameViewportProps) {
  const ref = useRef<HTMLDivElement>(null);
  const press = useRef<{
    id: number;
    startX: number;
    startY: number;
    x: number;
    y: number;
    moved: boolean;
  } | null>(null);
  const [view, setView] = useState<ViewTransform>(IDENTITY);
  /** Whether the cursor is over a click target (see `isClickable`). */
  const [overTarget, setOverTarget] = useState(false);
  /** Whether a press has turned into a drag that pans the frame. */
  const [panning, setPanning] = useState(false);

  // React attaches wheel listeners as passive, so preventDefault (which stops
  // the page scrolling while zooming) needs a native listener.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = el.getBoundingClientRect();
      const delta = event.deltaMode === 1 ? event.deltaY * LINE_HEIGHT_PX : event.deltaY;
      const factor = Math.exp(-delta * WHEEL_SENSITIVITY);
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      setView((v) => zoomAt(v, px, py, factor, rect.width, rect.height));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const zoomAtCentre = (factor: number) => {
    const rect = ref.current?.getBoundingClientRect();
    if (!rect) return;
    setView((v) => zoomAt(v, rect.width / 2, rect.height / 2, factor, rect.width, rect.height));
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    if (view.scale <= MIN_SCALE && onPick === undefined) return;
    event.currentTarget.setPointerCapture?.(event.pointerId);
    press.current = {
      id: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      x: event.clientX,
      y: event.clientY,
      moved: false,
    };
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const targets = onPick !== undefined && isClickable !== undefined;
    if (onHover !== undefined || targets) {
      const rect = event.currentTarget.getBoundingClientRect();
      const point = viewportToSource(
        event.clientX - rect.left,
        event.clientY - rect.top,
        view,
        rect.width,
        rect.height,
        width,
        height,
      );
      onHover?.(point);
      if (targets) setOverTarget(point !== null && isClickable(point));
    }
    const p = press.current;
    if (p === null || p.id !== event.pointerId) return;
    if (Math.hypot(event.clientX - p.startX, event.clientY - p.startY) > CLICK_SLOP_PX) {
      p.moved = true;
      if (view.scale > MIN_SCALE) setPanning(true);
    }
    const dx = event.clientX - p.x;
    const dy = event.clientY - p.y;
    p.x = event.clientX;
    p.y = event.clientY;
    if (p.moved && view.scale > MIN_SCALE) {
      const rect = event.currentTarget.getBoundingClientRect();
      setView((v) => panBy(v, dx, dy, rect.width, rect.height));
    }
  };

  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const p = press.current;
    if (p === null || p.id !== event.pointerId) return;
    press.current = null;
    setPanning(false);
    if (p.moved || onPick === undefined) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = viewportToSource(
      event.clientX - rect.left,
      event.clientY - rect.top,
      view,
      rect.width,
      rect.height,
      width,
      height,
    );
    if (point !== null) onPick(point);
  };

  const cancelPress = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (press.current?.id === event.pointerId) {
      press.current = null;
      setPanning(false);
    }
  };

  const onPointerLeave = () => {
    setOverTarget(false);
    onHover?.(null);
  };

  const zoomed = view.scale > MIN_SCALE;
  const classes = ['frame-viewport'];
  // Cursor: a hand while dragging; otherwise, while picking, a pointer over
  // click targets and an arrow elsewhere; when only zoomed, an open hand.
  if (panning) classes.push('frame-viewport--panning');
  else if (onPick !== undefined) {
    classes.push('frame-viewport--picking');
    if (isClickable !== undefined && overTarget) classes.push('frame-viewport--target');
  } else if (zoomed) classes.push('frame-viewport--zoomed');

  // Markers share the image's zoom and pan, and are counter-scaled so they
  // stay the same size on screen.
  const layer =
    src && markers && markers.length > 0 ? (
      <div
        className="frame-viewport__layer"
        aria-hidden="true"
        style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}
      >
        {markers.map((m, i) => (
          <span
            key={m.id}
            className={
              m.tone ? `frame-viewport__marker frame-viewport__marker--${m.tone}` : 'frame-viewport__marker'
            }
            style={{
              left: `${(m.x / width) * 100}%`,
              top: `${(m.y / height) * 100}%`,
              transform: `translate(-50%, -50%) scale(${1 / view.scale})`,
            }}
          >
            <span className="frame-viewport__marker-label">{m.label || String(i + 1)}</span>
          </span>
        ))}
      </div>
    ) : null;

  return (
    <div className="frame-viewport-wrap">
      <div
        ref={ref}
        className={classes.join(' ')}
        style={{ width: `min(100%, calc(68vh * ${width / height}))`, aspectRatio: `${width} / ${height}` }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={cancelPress}
        onPointerLeave={onPointerLeave}
        // While placing points, a double-click would add two points, so it
        // does not reset the zoom. The Reset zoom button still works.
        onDoubleClick={onPick === undefined ? () => setView(IDENTITY) : undefined}
      >
        {src ? (
          <>
          <img
            className="frame-viewport__image"
            src={src}
            alt={alt}
            draggable={false}
            style={{
              transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`,
              imageRendering: view.scale >= PIXELATED_SCALE ? 'pixelated' : 'auto',
            }}
          />
          {overlay ? (
            <div
              className="frame-viewport__layer"
              aria-hidden="true"
              style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}
            >
              {overlay}
            </div>
          ) : null}
          {layer}
          </>
        ) : (
          <div className="frame-viewport__empty">Loading frame…</div>
        )}
      </div>
      <div className="frame-viewport__zoom" role="group" aria-label="Zoom">
        <button
          type="button"
          aria-label="Zoom out"
          disabled={!zoomed}
          onClick={() => zoomAtCentre(1 / BUTTON_FACTOR)}
        >
          −
        </button>
        <output aria-label="Zoom level">{Math.round(view.scale * 100)}%</output>
        <button
          type="button"
          aria-label="Zoom in"
          disabled={view.scale >= MAX_SCALE}
          onClick={() => zoomAtCentre(BUTTON_FACTOR)}
        >
          +
        </button>
        <button type="button" disabled={!zoomed} onClick={() => setView(IDENTITY)}>
          Reset zoom
        </button>
      </div>
    </div>
  );
}
