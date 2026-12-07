import type { BallReprojection, PersonReprojection, ReprojectionVerdict, SceneReprojection } from './world-api';
import {
  flagged,
  GROUP_LABEL,
  partName,
  pct,
  px,
  shiftWords,
  STATUS_COLOUR,
  STATUS_LABEL,
  STATUS_MARK,
  VERDICT_COLOUR,
  VERDICT_LABEL,
  VERDICT_MARK,
  verdictCounts,
} from './reprojection';

function Verdict({ verdict }: { readonly verdict: ReprojectionVerdict }) {
  return (
    <span className="reprojection__verdict" data-verdict={verdict}>
      <span style={{ color: VERDICT_COLOUR[verdict] }} aria-hidden="true">
        {VERDICT_MARK[verdict]}
      </span>{' '}
      {VERDICT_LABEL[verdict]}
    </span>
  );
}

function PersonDetails({ person, r }: { readonly person: PersonReprojection; readonly r: SceneReprojection }) {
  const { fit, box, labels } = person;
  const far = r.thresholds.far_fraction;
  return (
    <div className="reprojection__person" aria-label={`Reprojection of ${person.key}`}>
      <h4>
        {person.key}: <Verdict verdict={person.verdict} />
      </h4>
      <dl className="bodies__facts">
        <dt>Compared</dt>
        <dd>
          {person.source === 'body'
            ? `${person.count} joint${person.count === 1 ? '' : 's'} against the 2D landmarks`
            : 'no body: its ground point against the feet'}
        </dd>
        <dt>Error</dt>
        <dd>
          {px(person.median_px)} median ({pct(person.median_fraction, 1)} of its {px(person.size_px, 0)} size)
          {person.far_share !== null && person.source === 'body' ? `; ${pct(person.far_share)} beyond ${pct(far)}` : ''}
        </dd>
        {fit !== null ? (
          <>
            <dt>Shift</dt>
            <dd>
              {shiftWords(fit.offset_px)} ({pct(fit.offset_fraction, 1)}): where it stands
            </dd>
            <dt>Size</dt>
            <dd>×{fit.scale.toFixed(2)}: its depth along the rays, or its stature</dd>
            <dt>Pose</dt>
            <dd>
              {px(fit.residual_px)} left over ({pct(fit.residual_fraction, 1)})
            </dd>
          </>
        ) : null}
        {box !== null ? (
          <>
            <dt>Box</dt>
            <dd>
              {box.source === 'mesh' ? 'mesh' : 'joints'} top {box.top_px > 0 ? '+' : ''}
              {box.top_px.toFixed(0)} px, bottom {box.bottom_px > 0 ? '+' : ''}
              {box.bottom_px.toFixed(0)} px; height ×{box.height_ratio.toFixed(2)}
            </dd>
          </>
        ) : null}
        {person.silhouette_iou !== null ? (
          <>
            <dt>Silhouette</dt>
            <dd>{person.silhouette_iou.toFixed(2)} overlap with the detector’s mask</dd>
          </>
        ) : null}
        {person.fit_median_px !== null ? (
          <>
            <dt>When fitted</dt>
            <dd>
              {px(person.fit_median_px)}
              {person.scene_shift_m ? `; moved ${person.scene_shift_m.toFixed(2)} m by the scene` : '; not moved by the scene'}
            </dd>
          </>
        ) : null}
        {labels !== null ? (
          <>
            <dt>Hand labels</dt>
            <dd>
              {px(labels.median_px)} over {labels.count} points ({labels.task_id}); the 2D landmarks{' '}
              {px(labels.landmarks_median_px)}
            </dd>
          </>
        ) : null}
      </dl>
      {person.groups.length > 0 ? (
        <table className="reprojection__table">
          <caption className="visually-hidden">Error by body region</caption>
          <thead>
            <tr>
              <th scope="col">Region</th>
              <th scope="col">Points</th>
              <th scope="col">Median</th>
              <th scope="col">Worst</th>
            </tr>
          </thead>
          <tbody>
            {person.groups.map((g) => (
              <tr key={g.group} data-status={g.status ?? 'none'}>
                <th scope="row">
                  <span
                    className="reprojection__mark"
                    style={{ color: g.status ? STATUS_COLOUR[g.status] : undefined }}
                    aria-hidden="true"
                  >
                    {g.status ? (STATUS_MARK[g.status] ?? '') : ''}
                  </span>
                  {GROUP_LABEL[g.group] ?? g.group}
                </th>
                <td>{g.count}</td>
                <td>
                  {g.median_px !== null ? `${g.median_px.toFixed(1)} px (${pct(g.median_fraction)})` : '—'}
                  {g.status ? <span className="visually-hidden"> {STATUS_LABEL[g.status]}</span> : null}
                </td>
                <td>{g.worst ? partName(g.worst) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      <ul className="bodies__list">
        {person.reasons.map((reason) => (
          <li key={reason}>{reason}</li>
        ))}
      </ul>
    </div>
  );
}

function BallDetails({ ball }: { readonly ball: BallReprojection }) {
  return (
    <div className="reprojection__person" aria-label="Reprojection of the ball">
      <h4>
        Ball: <Verdict verdict={ball.verdict} />
      </h4>
      <dl className="bodies__facts">
        <dt>Centre</dt>
        <dd>{px(ball.error_px)} from its detection</dd>
        <dt>Size</dt>
        <dd>
          {px(ball.predicted_diameter_px)} at its 3D position; detected {px(ball.observed_diameter_px)}
          {ball.size_ratio !== null ? ` (×${ball.size_ratio.toFixed(2)})` : ''}
        </dd>
        {ball.path_rms_px !== null ? (
          <>
            <dt>Path</dt>
            <dd>{px(ball.path_rms_px)} rms through the neighbouring frames</dd>
          </>
        ) : null}
      </dl>
      <ul className="bodies__list">
        {ball.reasons.map((reason) => (
          <li key={reason}>{reason}</li>
        ))}
      </ul>
    </div>
  );
}

/**
 * The reprojection check: every person and the ball of the world scene drawn
 * back through the recording camera, against what the frame shows. The
 * scene's summary, the selected object's numbers, and the people to look at.
 */
export function ReprojectionPanel({
  reprojection,
  selectedKey,
  onSelect,
  showOverlay,
  onShowOverlay,
}: {
  readonly reprojection: SceneReprojection | null;
  readonly selectedKey: string | null;
  readonly onSelect: (key: string) => void;
  readonly showOverlay: boolean;
  readonly onShowOverlay: (show: boolean) => void;
}) {
  if (reprojection === null) {
    return (
      <section className="selection__section" aria-label="Reprojection check">
        <h3>Reprojection check</h3>
        <p className="selection__note">Needs a calibration with a full camera: the scene is drawn back through it.</p>
      </section>
    );
  }
  const r = reprojection;
  const person = selectedKey !== null ? (r.people.find((p) => p.key === selectedKey) ?? null) : null;
  const toLook = flagged(r);
  const t = r.thresholds;
  return (
    <section className="selection__section" aria-label="Reprojection check">
      <h3>Reprojection check</h3>
      <p className="selection__note">
        The 3D scene drawn back through the recording camera, where the scene put each object, against the frame:{' '}
        {r.people.length} {r.people.length === 1 ? 'person' : 'people'}, {verdictCounts(r)}.
        {r.landmark_model ? ` 2D landmarks: ${r.landmark_model}${r.landmark_source === 'ground_positions' ? ' (the ground positions’ own)' : ''}.` : ''}
      </p>
      <label className="reprojection__toggle">
        <input type="checkbox" checked={showOverlay} onChange={(e) => onShowOverlay(e.target.checked)} />
        Show on the frame
      </label>
      {person !== null ? (
        <PersonDetails person={person} r={r} />
      ) : selectedKey === 'ball' && r.ball !== null ? (
        <BallDetails ball={r.ball} />
      ) : null}
      {toLook.length > 0 ? (
        <div className="selection__group">
          <h4>To look at</h4>
          <ul className="reprojection__flagged">
            {toLook.map((p) => (
              <li key={p.key}>
                <button type="button" className="selection__link" onClick={() => onSelect(p.key)} aria-pressed={p.key === selectedKey}>
                  {p.key}
                </button>{' '}
                <Verdict verdict={p.verdict} /> {px(p.median_px)} ({pct(p.median_fraction)})
              </li>
            ))}
          </ul>
        </div>
      ) : person === null ? (
        <p className="selection__note">Nobody is flagged. Pick a person to see their numbers.</p>
      ) : null}
      <p className="selection__note">
        A joint agrees within {pct(t.agree_fraction)} of the player’s size (about the 2D model’s own error) and is far off
        beyond {pct(t.far_fraction)}; landmarks under {t.min_confidence} confidence are drawn, not counted. This shows
        the scene is consistent with the frame, not that it is right: other bodies can draw the same figure.
      </p>
      {r.notes.map((n) => (
        <p key={n} className="selection__note">
          {n}
        </p>
      ))}
    </section>
  );
}
