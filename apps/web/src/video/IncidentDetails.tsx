import type { IncidentRecord, IncidentVerification } from './incidents-api';
import { describeIncidentMethod } from './selection-method';
import { formatClock } from './timeline';

/** Stored timing, annotations and the reopen check for one incident. */
export function IncidentDetails({
  incident,
  verification,
}: {
  readonly incident: IncidentRecord;
  readonly verification: IncidentVerification | null;
}) {
  const t = incident.timing;
  const { note, points } = incident.annotations;
  return (
    <section className="frame-panel" aria-label="Incident details">
      <h2>Incident</h2>
      <dl className="frame-panel__facts">
        <dt>ID</dt>
        <dd>{incident.id}</dd>
        <dt>Video</dt>
        <dd title={incident.video.source_path}>{incident.video.file_name}</dd>
        <dt>Video ID</dt>
        <dd>{incident.video.video_id}</dd>
        <dt>PTS</dt>
        <dd>{t.pts}</dd>
        <dt>Time base</dt>
        <dd>
          {t.time_base.numerator}/{t.time_base.denominator} s
        </dd>
        <dt>Exact time</dt>
        <dd>{t.time_exact} s</dd>
        <dt>Time</dt>
        <dd>{formatClock(t.time_s)}</dd>
        <dt>Frame index</dt>
        <dd>
          {t.frame_index} (frame {t.frame_index + 1} of {t.frame_count.toLocaleString()})
        </dd>
        <dt>Frame rate</dt>
        <dd>
          {t.measured_frame_rate === null ? 'unknown' : `${t.measured_frame_rate.toFixed(3)} fps`}
          {t.is_variable_frame_rate ? ' · variable' : ''}
        </dd>
        <dt>Chosen by</dt>
        <dd>{describeIncidentMethod(incident)}</dd>
        <dt>Saved</dt>
        <dd>{new Date(incident.created_at).toLocaleString()}</dd>
      </dl>
      {note ? <p className="sequence-note">{note}</p> : null}
      {points.length > 0 ? (
        <ol className="sequence-points" aria-label="Annotated points">
          {points.map((p) => (
            <li key={p.id}>
              {p.label || 'unlabelled'} · {p.x.toFixed(1)}, {p.y.toFixed(1)} px
            </li>
          ))}
        </ol>
      ) : null}
      {verification ? <VerificationResult verification={verification} /> : null}
    </section>
  );
}

function VerificationResult({ verification }: { readonly verification: IncidentVerification }) {
  if (verification.status === 'matches') {
    return (
      <p className="sequence-check sequence-check--ok" role="status">
        Source video checked: same file content, same frame index, and the re-decoded frame is
        pixel-identical to the stored image.
      </p>
    );
  }
  return (
    <div className="sequence-check sequence-check--bad" role="alert">
      <p>The reopened video does not match the stored incident.</p>
      <ul>
        {verification.messages.map((message) => (
          <li key={message}>{message}</li>
        ))}
      </ul>
    </div>
  );
}
