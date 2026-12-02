import { useState } from 'react';
import { CLASS_LABEL } from '../detection/detection';
import {
  trackColour,
  type CorrectionAction,
  type CorrectionScope,
  type PickedPerson,
  type PlayerTrack,
} from './player-tracks-api';

/** Correcting which track a person is on, by picking their box in the frame. */
export interface TracksCorrection {
  /** Clicking a box picks it (instead of nothing). */
  readonly editing: boolean;
  readonly onEditing: (on: boolean) => void;
  readonly picked: PickedPerson | null;
  readonly onClear: () => void;
  readonly busy: boolean;
  readonly error: string | null;
  /** Corrections made so far. */
  readonly count: number;
  readonly onApply: (action: CorrectionAction, trackId: number | null, scope: CorrectionScope) => void;
  readonly onUndoLast: () => void;
  readonly onUndoAll: () => void;
}

const NEW = 'new';
const NONE = 'none';

function trackLabel(t: PlayerTrack): string {
  return `Track ${t.track_id} (${CLASS_LABEL[t.class_name].toLowerCase()}, frames ${t.first_frame_index}–${t.last_frame_index})`;
}

/**
 * Pick a person's box in the frame and say which track they belong to: an
 * existing track, a new one, or none. "From this frame on" exchanges the
 * rest of both tracks, so one correction undoes an ID swap.
 */
export function TrackCorrectionSection({
  correction,
  tracks,
  here,
}: {
  readonly correction: TracksCorrection;
  /** Every track. */
  readonly tracks: readonly PlayerTrack[];
  /** The track IDs in the frame on screen. */
  readonly here: ReadonlySet<number>;
}) {
  const { picked } = correction;
  const [target, setTarget] = useState<string>('');
  const [scope, setScope] = useState<CorrectionScope>('forward');
  // Choices are for the person picked; start afresh for each.
  const pickedKey = picked ? `${picked.frameIndex}:${picked.detectionId}` : null;
  const [choiceFor, setChoiceFor] = useState<string | null>(null);
  if (pickedKey !== choiceFor) {
    setChoiceFor(pickedKey);
    setTarget('');
    setScope('forward');
  }

  const others = tracks.filter((t) => t.track_id !== picked?.trackId);
  const nearby = others.filter((t) => here.has(t.track_id));
  const elsewhere = others.filter((t) => !here.has(t.track_id));
  const untracked = picked !== null && picked.trackId === null;
  const apply = () => {
    if (target === '') return;
    if (target === NEW) correction.onApply('new', null, untracked ? 'frame' : scope);
    else if (target === NONE) correction.onApply('remove', null, scope);
    else correction.onApply('assign', Number(target), untracked ? 'frame' : scope);
  };

  return (
    <section className="track-correction" aria-label="Correct the tracks">
      <h3>Correct the tracks</h3>
      <label className="camera-track__toggle">
        <input type="checkbox" checked={correction.editing} onChange={(e) => correction.onEditing(e.target.checked)} />
        Pick a person in the frame to say which track they are on (people on no track are drawn grey and dashed)
      </label>
      {correction.editing && picked === null ? (
        <p className="frame-panel__note">Click a person&apos;s box in the frame.</p>
      ) : null}
      {picked !== null ? (
        <div className="track-correction__form">
          <p className="frame-panel__note">
            {picked.trackId === null ? (
              'On no track'
            ) : (
              <>
                <span className="player-track__swatch" style={{ background: trackColour(picked.trackId) }} />
                On track <strong>{picked.trackId}</strong>
              </>
            )}{' '}
            in frame {picked.frameIndex} ({picked.detectionId}).
          </p>
          <label>
            Belongs to{' '}
            <select
              aria-label="Track the person belongs to"
              value={target}
              disabled={correction.busy}
              onChange={(e) => setTarget(e.target.value)}
            >
              <option value="">Choose…</option>
              {nearby.length > 0 ? (
                <optgroup label="In this frame">
                  {nearby.map((t) => (
                    <option key={t.track_id} value={t.track_id}>
                      {trackLabel(t)}
                    </option>
                  ))}
                </optgroup>
              ) : null}
              {elsewhere.length > 0 ? (
                <optgroup label="Other tracks">
                  {elsewhere.map((t) => (
                    <option key={t.track_id} value={t.track_id}>
                      {trackLabel(t)}
                    </option>
                  ))}
                </optgroup>
              ) : null}
              <option value={NEW}>A new track</option>
              {picked.trackId !== null ? <option value={NONE}>No track (not a person to follow)</option> : null}
            </select>
          </label>
          {untracked ? (
            <p className="frame-panel__note">Someone on no track is put on the track in this frame only.</p>
          ) : (
            <fieldset className="track-correction__scope" disabled={correction.busy}>
              <legend>For</legend>
              <label>
                <input type="radio" name="track-correction-scope" checked={scope === 'forward'} onChange={() => setScope('forward')} />
                This frame on: the rest of both tracks change places (fixes a swap)
              </label>
              <label>
                <input type="radio" name="track-correction-scope" checked={scope === 'frame'} onChange={() => setScope('frame')} />
                This frame only
              </label>
            </fieldset>
          )}
          <div className="track-correction__buttons">
            <button type="button" disabled={target === '' || correction.busy} onClick={apply}>
              Correct
            </button>
            <button type="button" disabled={correction.busy} onClick={correction.onClear}>
              Cancel
            </button>
          </div>
        </div>
      ) : null}
      {correction.error ? (
        <p className="frame-tool__error" role="alert">
          {correction.error}
        </p>
      ) : null}
      {correction.count > 0 ? (
        <div className="track-correction__buttons">
          <span className="frame-panel__note">
            {correction.count} correction{correction.count === 1 ? '' : 's'} (kept when tracking again)
          </span>
          <button type="button" disabled={correction.busy} onClick={correction.onUndoLast}>
            Undo last
          </button>
          <button type="button" disabled={correction.busy} onClick={correction.onUndoAll}>
            Undo all
          </button>
        </div>
      ) : null}
    </section>
  );
}
