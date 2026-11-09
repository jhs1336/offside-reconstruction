import type { PitchDimensions } from './pitch-dimensions';

/**
 * Named camera viewpoints. `free` means "leave the camera where it is".
 * Every other value corresponds to a preset in {@link cameraPresetFor}.
 */
export type CameraView = 'free' | 'default' | 'top' | 'sideline' | 'offside';

/**
 * A view request from the UI. The `nonce` makes repeated clicks on the
 * same preset re-apply it; React effects only fire when deps change.
 */
export interface ViewRequest {
  readonly view: CameraView;
  readonly nonce: number;
  /** For the `offside` preset: world X of the offside plane in metres. */
  readonly offsideX?: number;
}

export interface CameraPreset {
  readonly position: [number, number, number];
  readonly target: [number, number, number];
}

const clamp = (v: number, lo: number, hi: number) =>
  Math.min(Math.max(v, lo), hi);

/**
 * Pure helper: compute the camera position and look-at target for a
 * named preset, given the current pitch. Easy to unit-test.
 */
export function cameraPresetFor(
  view: Exclude<CameraView, 'free'>,
  dimensions: PitchDimensions,
  offsideX: number,
): CameraPreset {
  const L = dimensions.length;
  const W = dimensions.width;
  const cx = L / 2;
  const cz = W / 2;

  switch (view) {
    case 'default':
      return {
        position: [cx, 55, W + 60],
        target: [cx, 0, cz],
      };
    case 'top':
      return {
        position: [cx, Math.max(L, W) * 1.1, cz + 0.001],
        target: [cx, 0, cz],
      };
    case 'sideline':
      return {
        position: [cx, 18, -35],
        target: [cx, 1, cz],
      };
    case 'offside': {
      const x = clamp(offsideX, 0, L);
      return {
        position: [x, 1.8, -8],
        target: [x, 1.2, W + 8],
      };
    }
  }
}
