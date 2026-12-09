import type {
  AutomaticCalibration,
  CalibrationLineInput,
  CalibrationPointInput,
  Confidence,
  Landmark,
  PitchLine,
} from './calibration-api';
import { CameraSummary } from './CameraSummary';

interface AutomaticResultsProps {
  readonly result: AutomaticCalibration | null;
  readonly pending: boolean;
  readonly error: string | null;
  readonly landmarks: readonly Landmark[];
  /** The user's corrections. */
  readonly points: readonly CalibrationPointInput[];
  readonly activeId: string | null;
  readonly onSelect: (landmarkId: string) => void;
  readonly onRemove: (landmarkId: string) => void;
  /** Switch this frame to manual calibration. */
  readonly onManual: () => void;
  /** True when the user has turned the pitch end for end. */
  readonly swapEnds: boolean;
  readonly onSwapEnds: (swap: boolean) => void;
  /** The user's drawn lines, with the template's names for them. */
  readonly lines?: readonly CalibrationLineInput[];
  readonly templateLines?: readonly PitchLine[];
  readonly activeLineId?: string | null;
  readonly onSelectLine?: (lineId: string) => void;
  readonly onRemoveLine?: (lineId: string) => void;
}

const ENDS: Record<string, string> = {
  swapped_by_user: 'You swapped the ends.',
  swapped_to_match_other_frames:
    'The ends were swapped to match where other frames of this video put the camera.',
};

const CONFIDENCE: Record<Confidence, { readonly title: string; readonly text: string }> = {
  high: {
    title: 'High confidence',
    text: 'The pitch lines were found and every check passed. Check that the lines sit on the painted markings, then save.',
  },
  medium: {
    title: 'Medium confidence',
    text: 'Probably right. Check the lines carefully before saving, and correct any that are off.',
  },
  low: {
    title: 'Low confidence',
    text: 'Do not rely on this without checking. Correct the lines that are off, or calibrate manually.',
  },
};

const px = (value: number | null | undefined) =>
  value === null || value === undefined ? '–' : value.toFixed(1);
const share = (value: number) => `${Math.round(value * 100)}%`;

/** The automatic calibration's rating, what it found, and the user's corrections. */
export function AutomaticResults({
  result,
  pending,
  error,
  landmarks,
  points,
  activeId,
  onSelect,
  onRemove,
  onManual,
  swapEnds,
  onSwapEnds,
  lines = [],
  templateLines = [],
  activeLineId = null,
  onSelectLine,
  onRemoveLine,
}: AutomaticResultsProps) {
  const names = new Map(landmarks.map((l) => [l.id, l.name]));
  const corrections = new Map((result?.corrections ?? []).map((c) => [c.landmark_id, c]));
  const lineNames = new Map(templateLines.map((l) => [l.id, l.name]));
  const lineCorrections = new Map((result?.line_corrections ?? []).map((c) => [c.line_id, c]));
  const ok = result?.status === 'ok' ? result : null;
  const level = ok?.confidence ?? null;

  return (
    <section className="frame-panel calibration__results" aria-label="Calibration result">
      <h2>
        Automatic calibration{' '}
        {pending && result !== null ? <span className="frame-panel__note">· updating…</span> : null}
      </h2>
      {result === null && error === null ? (
        <p className="frame-panel__note" role="status">
          Finding the pitch lines… The first frame can take several seconds while the model loads.
        </p>
      ) : null}
      {error ? (
        <div className="calibration-auto__problem" role="alert">
          <p>The automatic calibration could not run: {error}</p>
          <button type="button" onClick={onManual}>
            Calibrate manually
          </button>
        </div>
      ) : null}
      {result?.status === 'failed' ? (
        <div className="calibration-auto__problem" role="alert">
          <p>No calibration was found: too few pitch markings were recognised in this frame.</p>
          <button type="button" onClick={onManual}>
            Calibrate manually
          </button>
        </div>
      ) : null}
      {level !== null ? (
        <div className={`calibration-confidence calibration-confidence--${level}`} role="status">
          <strong>{CONFIDENCE[level].title}</strong>
          <span>{CONFIDENCE[level].text}</span>
        </div>
      ) : null}
      {ok?.dimensions ? (
        <dl className="frame-panel__facts">
          <dt>Markings found</dt>
          <dd>{ok.quality?.markings_seen ?? ok.markings.length}</dd>
          <dt>Pitch size</dt>
          <dd>
            {ok.dimensions.length.toFixed(1)} × {ok.dimensions.width.toFixed(1)} m
            <span className="frame-panel__note">
              {ok.dimensions_measured
                ? ' · measured from the frame'
                : ' · standard size (this view does not show enough of the pitch to measure it)'}
            </span>
          </dd>
          <dt>Lens correction</dt>
          <dd>{ok.lens_k === 0 ? 'none' : `k = ${ok.lens_k.toFixed(3)}`}</dd>
        </dl>
      ) : null}
      {result && result.warnings.length > 0 ? (
        <ul className="frame-panel__warnings">
          {result.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      ) : null}
      {ok ? (
        <div className="frame-panel__row calibration-auto__ends">
          <button type="button" aria-pressed={swapEnds} onClick={() => onSwapEnds(!swapEnds)}>
            Swap ends
          </button>
          <span className="frame-panel__note">
            {ENDS[ok.ends ?? ''] ??
              'If the left and right goals are the wrong way round (common from behind a goal), swap them.'}
          </span>
        </div>
      ) : null}
      {ok ? <CameraSummary camera={ok.camera} pitchWidth={ok.dimensions?.width ?? 68} /> : null}

      <h3>Your corrections</h3>
      {points.length === 0 && lines.length === 0 ? (
        <p className="frame-panel__note">
          None. If a line is off, choose a landmark on it and click where that landmark really is, or draw over
          where the painted line really runs (useful when none of its corners is in view).
        </p>
      ) : null}
      {points.length === 0 ? null : (
        <table className="calibration-points">
          <thead>
            <tr>
              <th>#</th>
              <th>Landmark</th>
              <th title="Distance from your point to where the calibration puts the landmark">Miss px</th>
              <th>
                <span className="visually-hidden">Remove</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {points.map((p, i) => {
              const c = corrections.get(p.landmark_id);
              const missed = c !== undefined && !c.followed;
              const classes = [];
              if (p.landmark_id === activeId) classes.push('calibration-points__row--active');
              if (missed) classes.push('calibration-points__row--rejected');
              return (
                <tr key={p.landmark_id} className={classes.join(' ') || undefined}>
                  <td>{i + 1}</td>
                  <td>
                    <button
                      type="button"
                      className="calibration-points__name"
                      onClick={() => onSelect(p.landmark_id)}
                    >
                      {names.get(p.landmark_id) ?? p.landmark_id}
                    </button>
                    {missed ? <span className="calibration-points__flag"> not followed</span> : null}
                  </td>
                  <td>{px(c?.image_error_px)}</td>
                  <td>
                    <button
                      type="button"
                      aria-label={`Remove ${names.get(p.landmark_id) ?? p.landmark_id}`}
                      onClick={() => onRemove(p.landmark_id)}
                    >
                      ×
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {lines.length === 0 ? null : (
        <table className="calibration-points" aria-label="Drawn lines">
          <thead>
            <tr>
              <th>#</th>
              <th>Line</th>
              <th title="How far the calibration's line passes from the farther end of your line">Miss px</th>
              <th>
                <span className="visually-hidden">Remove</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {lines.map((l, i) => {
              const c = lineCorrections.get(l.line_id);
              const missed = c !== undefined && !c.followed;
              const name = lineNames.get(l.line_id) ?? l.line_id;
              const classes = [];
              if (l.line_id === activeLineId) classes.push('calibration-points__row--active');
              if (missed) classes.push('calibration-points__row--rejected');
              return (
                <tr key={l.line_id} className={classes.join(' ') || undefined}>
                  <td>{i + 1}</td>
                  <td>
                    <button type="button" className="calibration-points__name" onClick={() => onSelectLine?.(l.line_id)}>
                      {name}
                    </button>
                    {missed ? <span className="calibration-points__flag"> not followed</span> : null}
                  </td>
                  <td>{px(c?.image_error_px)}</td>
                  <td>
                    <button type="button" aria-label={`Remove ${name}`} onClick={() => onRemoveLine?.(l.line_id)}>
                      ×
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      {ok?.quality ? (
        <details className="calibration-auto__details">
          <summary>Technical details</summary>
          <dl className="frame-panel__facts">
            <dt>Line points used</dt>
            <dd>{ok.quality.support_points}</dd>
            <dt>Fit error</dt>
            <dd>RMS {px(ok.quality.residual_rms_px)} px</dd>
            <dt>Uncertainty</dt>
            <dd>
              {px(ok.quality.uncertainty_p90_px)} px (90% of the visible pitch) · max{' '}
              {px(ok.quality.uncertainty_max_px)} px
            </dd>
            <dt>Network agrees</dt>
            <dd>
              landmarks {share(ok.quality.keypoint_agreement)} · lines {share(ok.quality.line_agreement)}
            </dd>
            <dt>Started from</dt>
            <dd>
              {ok.hypothesis === 'track' ? 'the camera track' : (ok.hypothesis ?? '–')}
              {ok.names_from === 'geometry' ? ' · lines named by their geometry alone' : ''}
            </dd>
            <dt>Time</dt>
            <dd>
              {Object.entries(ok.timings_ms)
                .map(([k, v]) => `${k} ${Math.round(v)} ms`)
                .join(' · ')}
            </dd>
          </dl>
        </details>
      ) : null}
    </section>
  );
}
