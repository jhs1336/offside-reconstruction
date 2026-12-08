import { useState } from 'react';
import type { FixedCameraState } from './use-fixed-camera';

interface FixedCameraPanelProps {
  readonly state: FixedCameraState;
}

/**
 * The fixed-camera setting for the whole video: a camera that never moves
 * and pans, tilts and zooms by software (a Veo) or on a fixed head. Frames
 * the automatic calibration rates low are then carried over from the
 * video's other calibrated frames by matching what the two frames show, and
 * the camera's position, once calibrated frames have found it, is held.
 * Nothing about where the camera is (its height, say) is assumed before
 * then.
 */
export function FixedCameraPanel({ state }: FixedCameraPanelProps) {
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const camera = state.camera;

  const toggle = (next: boolean) => {
    setSaving(true);
    setError(null);
    state.save(next).then(
      () => setSaving(false),
      (err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
        setSaving(false);
      },
    );
  };

  return (
    <section className="frame-panel fixed-camera" aria-label="Fixed camera">
      <h2>Fixed camera</h2>
      <label className="line-colours__toggle">
        <input
          type="checkbox"
          checked={state.fixed}
          disabled={!state.loaded || saving}
          onChange={(event) => toggle(event.target.checked)}
        />
        The camera never moves: it pans, tilts and zooms by software (e.g. Veo) or on a fixed head
      </label>
      <p className="frame-panel__note">
        For the whole video. When a frame&apos;s own lines are not enough, automatic calibration then carries over
        the calibration of another calibrated frame of this video, by matching what the two frames show (the
        pitch, stands, trees and buildings), and fits it to this frame&apos;s lines where it can. Camera tracking
        and every calibration also hold the camera where the calibrated frames put it.
      </p>
      <p className="frame-panel__note" data-testid="camera-position">
        {camera === null
          ? 'Where the camera is: reading…'
          : camera.found && camera.position_m
            ? `Where the camera is, from ${camera.sources.length} calibrated frame${camera.sources.length === 1 ? '' : 's'}: ` +
              `${camera.height_m?.toFixed(1)} m up, at x ${camera.position_m[0].toFixed(1)} m, z ${camera.position_m[2].toFixed(1)} m ` +
              `(± ${camera.sigma_m?.toFixed(1)} m).`
            : 'Where the camera is: not found yet. Nothing is assumed; calibrate a frame of this video (manually if need be) and its camera will be used for the others.'}
      </p>
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
    </section>
  );
}
