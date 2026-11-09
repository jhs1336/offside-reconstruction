import type { VideoDetails } from './api';
import { formatClock } from './timeline';

/** Facts about the loaded video, including any timing warnings from the probe. */
export function VideoInfo({ fileName, details }: { readonly fileName: string; readonly details: VideoDetails }) {
  const fps = details.measured_frame_rate;
  return (
    <section className="frame-panel" aria-label="Video">
      <h2>Video</h2>
      <dl className="frame-panel__facts">
        <dt>File</dt>
        <dd title={fileName}>{fileName}</dd>
        <dt>Size</dt>
        <dd>
          {details.width} × {details.height}
        </dd>
        <dt>Codec</dt>
        <dd>
          {details.codec_name}
          {details.pixel_format ? ` · ${details.pixel_format}` : ''}
        </dd>
        <dt>Frames</dt>
        <dd>{details.frame_count.toLocaleString()}</dd>
        <dt>Frame rate</dt>
        <dd>
          {fps === null ? 'unknown' : `${fps.toFixed(3)} fps (measured from PTS)`}
          {details.is_variable_frame_rate ? ' · variable' : ''}
        </dd>
        <dt>Span</dt>
        <dd>
          {formatClock(details.first_time_s)} – {formatClock(details.last_time_s)}
        </dd>
      </dl>
      {details.warnings.length > 0 ? (
        <ul className="frame-panel__warnings" aria-label="Timing warnings">
          {details.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
