/**
 * Zoom and pan state for the frame viewport, in viewport CSS pixels.
 * The image is drawn with `translate(x, y) scale(scale)` from its top-left
 * corner, so a viewport point (px, py) shows image point
 * ((px - x) / scale, (py - y) / scale).
 */
export interface ViewTransform {
  readonly scale: number;
  readonly x: number;
  readonly y: number;
}

export const IDENTITY: ViewTransform = { scale: 1, x: 0, y: 0 };
export const MIN_SCALE = 1;
export const MAX_SCALE = 16;
/** From this zoom, show individual pixels instead of smoothing them. */
export const PIXELATED_SCALE = 3;

// `+ 0` turns -0 into 0 so results compare cleanly.
const clamp = (value: number, lo: number, hi: number) => Math.min(Math.max(value, lo), hi) + 0;

/** Keep the zoomed image covering the whole viewport. */
export function clampPan(view: ViewTransform, width: number, height: number): ViewTransform {
  return {
    scale: view.scale,
    x: clamp(view.x, width - width * view.scale, 0),
    y: clamp(view.y, height - height * view.scale, 0),
  };
}

/** Zoom by `factor` while keeping the image point under (px, py) in place. */
export function zoomAt(
  view: ViewTransform,
  px: number,
  py: number,
  factor: number,
  width: number,
  height: number,
): ViewTransform {
  const scale = clamp(view.scale * factor, MIN_SCALE, MAX_SCALE);
  if (scale === view.scale) return view;
  const k = scale / view.scale;
  return clampPan({ scale, x: px - (px - view.x) * k, y: py - (py - view.y) * k }, width, height);
}

export function panBy(
  view: ViewTransform,
  dx: number,
  dy: number,
  width: number,
  height: number,
): ViewTransform {
  return clampPan({ scale: view.scale, x: view.x + dx, y: view.y + dy }, width, height);
}
