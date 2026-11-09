import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import {
  IDENTITY,
  MAX_SCALE,
  MIN_SCALE,
  PIXELATED_SCALE,
  panBy,
  zoomAt,
  type ViewTransform,
} from './zoom';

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
}

/**
 * Shows one frame with wheel/button zoom and drag-to-pan.
 * Double-click resets the zoom. Remount (change `key`) to reset per video.
 */
export function FrameViewport({ src, width, height, alt }: FrameViewportProps) {
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const [view, setView] = useState<ViewTransform>(IDENTITY);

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
    if (event.button !== 0 || view.scale <= MIN_SCALE) return;
    event.currentTarget.setPointerCapture?.(event.pointerId);
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (d === null || d.id !== event.pointerId) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const dx = event.clientX - d.x;
    const dy = event.clientY - d.y;
    drag.current = { id: d.id, x: event.clientX, y: event.clientY };
    setView((v) => panBy(v, dx, dy, rect.width, rect.height));
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (drag.current?.id === event.pointerId) drag.current = null;
  };

  const zoomed = view.scale > MIN_SCALE;

  return (
    <div className="frame-viewport-wrap">
      <div
        ref={ref}
        className={zoomed ? 'frame-viewport frame-viewport--zoomed' : 'frame-viewport'}
        style={{ width: `min(100%, calc(68vh * ${width / height}))`, aspectRatio: `${width} / ${height}` }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={() => setView(IDENTITY)}
      >
        {src ? (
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
