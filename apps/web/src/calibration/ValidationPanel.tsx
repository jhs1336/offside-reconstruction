import type { CalibrationValidation, Landmark, ResidualStats, ValidationCheck } from './calibration-api';

interface ValidationPanelProps {
  readonly validation: CalibrationValidation | null | undefined;
  readonly pending: boolean;
  readonly landmarks: readonly Landmark[];
  /** Automatic mode: choose a landmark to correct, starting with the worst. */
  readonly onCorrect?: () => void;
  /** Switch to manual calibration (automatic mode only). */
  readonly onManual?: () => void;
  /** The saved calibration's debug image, when there is one. */
  readonly debugUrl?: string | null;
}

const px = (value: number | null | undefined, digits = 1) =>
  value === null || value === undefined ? '–' : value.toFixed(digits);
const pct = (value: number | null | undefined) =>
  value === null || value === undefined ? '–' : `${Math.round(value * 100)}%`;

const EVIDENCE: Record<CalibrationValidation['evidence'], string> = {
  network_and_classical: 'the detected lines and the landmarks the network found',
  classical: 'the detected lines (the pitch-marking model is not installed, so they have no names)',
  clicks_only: 'your points only',
};

function StatsRow({ label, stats, note }: { label: string; stats: ResidualStats; note?: string }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td>{stats.count}</td>
      <td>{px(stats.rms_px)}</td>
      <td>{px(stats.median_px)}</td>
      <td>{px(stats.p90_px)}</td>
      <td>{px(stats.max_px)}</td>
      <td className="frame-panel__note">{note ?? ''}</td>
    </tr>
  );
}

function checkValue(c: ValidationCheck): string {
  const share = c.id.startsWith('min_');
  const show = (v: number | null) => (share ? pct(v) : `${px(v)} px`);
  return `${show(c.value)} (${c.kind === 'max' ? 'at most' : 'at least'} ${show(c.threshold)})`;
}

function Decision({ v, onCorrect, onManual }: {
  v: CalibrationValidation;
  onCorrect?: () => void;
  onManual?: () => void;
}) {
  const a = v.acceptance;
  const r = a.reliability;
  const record = r
    ? ` On ${r.frames.toLocaleString()} held-out frames, ${(r.wrong_rate * 100).toFixed(1)}% of calibrations ` +
      `with this decision were wrong (95% interval ${(r.wrong_rate_low * 100).toFixed(1)}–` +
      `${(r.wrong_rate_high * 100).toFixed(1)}%; wrong = a marking off by more than ${r.tolerance_px} px at 960 wide).`
    : '';
  if (a.decision === 'failed') {
    return (
      <div className="calibration-decision calibration-decision--failed" role="alert">
        <strong>No calibration</strong>
        <span>{a.reasons.join(' ')}</span>
        {onManual ? (
          <button type="button" onClick={onManual}>
            Calibrate manually
          </button>
        ) : null}
      </div>
    );
  }
  if (a.decision === 'accepted') {
    return (
      <div className="calibration-decision calibration-decision--accepted" role="status">
        <strong>Accepted automatically</strong>
        <span>Every check passed, so this calibration can be used without correcting it.{record}</span>
      </div>
    );
  }
  if (a.basis === 'user') {
    return (
      <div className="calibration-decision calibration-decision--user" role="status">
        <strong>Checked against the frame</strong>
        <span>
          You placed points, so you decide whether it is right. The checks below are advice: they were tuned
          on automatic calibrations.
        </span>
      </div>
    );
  }
  return (
    <div className="calibration-decision calibration-decision--review" role="alert">
      <strong>Needs your review</strong>
      <span>
        The confidence is not high enough to accept this calibration without a check.{record} Check the lines,
        and correct any that are off by clicking a landmark where it really is, or calibrate manually.
      </span>
      <div className="frame-panel__row">
        {onCorrect ? (
          <button type="button" onClick={onCorrect}>
            Correct it
          </button>
        ) : null}
        {onManual ? (
          <button type="button" onClick={onManual}>
            Calibrate manually
          </button>
        ) : null}
      </div>
    </div>
  );
}

/**
 * The calibration's validation: the decision, why, how reliable that
 * decision has proved, and the reprojection errors against the frame.
 */
export function ValidationPanel({
  validation: v,
  pending,
  landmarks,
  onCorrect,
  onManual,
  debugUrl,
}: ValidationPanelProps) {
  const names = new Map(landmarks.map((l) => [l.id, l.name]));
  if (v === null || v === undefined) {
    return (
      <section className="frame-panel calibration-validation" aria-label="Validation">
        <h2>Validation</h2>
        <p className="frame-panel__note">
          {pending ? 'Checking the calibration against the frame…' : 'Nothing to check yet.'}
        </p>
      </section>
    );
  }
  const a = v.acceptance;
  const placed = v.landmarks.filter((r) => r.source === 'click');
  const found = v.landmarks.filter((r) => r.source === 'network');
  return (
    <section className="frame-panel calibration-validation" aria-label="Validation">
      <h2>
        Validation {pending ? <span className="frame-panel__note">· updating…</span> : null}
      </h2>
      <Decision v={v} onCorrect={onCorrect} onManual={onManual} />
      {a.reasons.length > 0 && a.decision !== 'failed' ? (
        <ul className="frame-panel__warnings" aria-label="Why it is not accepted">
          {a.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      ) : null}
      {a.decision !== 'failed' ? (
        <>
          <p className="frame-panel__note">Checked against {EVIDENCE[v.evidence]}.</p>
          <table className="calibration-errors" aria-label="Reprojection error">
            <caption>Reprojection error, px</caption>
            <thead>
              <tr>
                <th scope="col">Against</th>
                <th scope="col">n</th>
                <th scope="col">RMS</th>
                <th scope="col">median</th>
                <th scope="col">p90</th>
                <th scope="col">max</th>
                <th scope="col">
                  <span className="visually-hidden">Note</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {v.landmark_stats.count ? <StatsRow label="Landmarks found" stats={v.landmark_stats} /> : null}
              {v.line_stats.count ? (
                <StatsRow label="Named line points" stats={v.line_stats} note="to their own marking" />
              ) : null}
              {v.any_line_stats.count ? (
                <StatsRow label="All line points" stats={v.any_line_stats} note="to the nearest marking" />
              ) : null}
              {v.click_stats.count ? <StatsRow label="Your points" stats={v.click_stats} /> : null}
            </tbody>
          </table>
          <dl className="frame-panel__facts">
            {v.explained_share !== null ? (
              <>
                <dt>Detected paint on a line</dt>
                <dd>
                  {pct(v.explained_share)} within {px(v.explained_px)} px of a predicted line
                </dd>
                <dt>Predicted lines found</dt>
                <dd>{pct(v.predicted_coverage)} of the predicted paint in view has detected paint on it</dd>
              </>
            ) : null}
            {v.uncertainty_p90_px !== null ? (
              <>
                <dt>Fit uncertainty</dt>
                <dd>{px(v.uncertainty_p90_px)} px (90% of the visible pitch)</dd>
              </>
            ) : null}
          </dl>
          {a.checks.length > 0 ? (
            <ul className="calibration-checks" aria-label="Acceptance checks">
              {a.checks.map((c) => (
                <li key={c.id} className={c.passed ? 'calibration-checks__pass' : 'calibration-checks__fail'}>
                  <span aria-hidden="true">{c.passed ? '✓' : '✗'}</span> {c.label}: {checkValue(c)}
                </li>
              ))}
            </ul>
          ) : null}
          {found.length + placed.length > 0 ? (
            <details className="calibration-auto__details">
              <summary>Landmark residuals</summary>
              <table className="calibration-points">
                <thead>
                  <tr>
                    <th>Landmark</th>
                    <th>From</th>
                    <th title="Distance to where the calibration puts it">Error px</th>
                    <th title="World position: x along, z across, y up">World (m)</th>
                  </tr>
                </thead>
                <tbody>
                  {[...placed, ...found].map((r) => (
                    <tr key={`${r.source}-${r.landmark_id}`}>
                      <td>{names.get(r.landmark_id) ?? r.landmark_id}</td>
                      <td>{r.source === 'click' ? 'you' : `network ${Math.round(r.confidence * 100)}%`}</td>
                      <td>{px(r.error_px)}</td>
                      <td>
                        {r.x.toFixed(1)}, {r.z.toFixed(1)}
                        {r.y ? `, ${r.y.toFixed(2)} up` : ''}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          ) : null}
          {v.lines.length > 0 ? (
            <details className="calibration-auto__details">
              <summary>Line residuals by marking</summary>
              <table className="calibration-points">
                <thead>
                  <tr>
                    <th>Marking</th>
                    <th>Points</th>
                    <th>Median px</th>
                    <th>p90 px</th>
                  </tr>
                </thead>
                <tbody>
                  {v.lines.map((l) => (
                    <tr key={l.class_id}>
                      <td>{l.class_id.replaceAll('_', ' ')}</td>
                      <td>{l.stats.count}</td>
                      <td>{px(l.stats.median_px)}</td>
                      <td>{px(l.stats.p90_px)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          ) : null}
        </>
      ) : null}
      {v.warnings.length > 0 ? (
        <ul className="frame-panel__warnings">
          {v.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      ) : null}
      {debugUrl ? (
        <p>
          <a href={debugUrl} target="_blank" rel="noreferrer">
            Open the saved debug image
          </a>
        </p>
      ) : null}
    </section>
  );
}
