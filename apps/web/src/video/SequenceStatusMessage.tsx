import type { IncidentRecord } from './incidents-api';
import type { SequenceStatus } from './use-incident-sequence';

/** What the sequence viewer shows above the frame while loading or on failure. */
export function SequenceStatusMessage({
  status,
  error,
  incident,
  fileName,
}: {
  readonly status: SequenceStatus;
  readonly error: string | null;
  readonly incident: IncidentRecord | null;
  readonly fileName: string | null;
}) {
  if (status === 'idle') {
    return <p className="frame-panel__note">Choose a stored incident to inspect its frames.</p>;
  }
  if (status === 'loading' || status === 'probing') {
    return (
      <p role="status">
        Opening {fileName ?? 'the source video'} and measuring the timestamp of every frame. A full
        match half can take a few minutes.
      </p>
    );
  }
  if (status === 'unavailable' || status === 'error') {
    return (
      <p className="frame-tool__error" role="alert">
        {error}
        {status === 'unavailable' && incident !== null ? ' Showing the stored frame only.' : ''}
      </p>
    );
  }
  return null;
}
