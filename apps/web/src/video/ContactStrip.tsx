import { frameThumbnailUrl } from './api';
import { contactWindow, formatClock, type Timeline } from './timeline';

interface ContactStripProps {
  readonly videoId: string;
  readonly timeline: Timeline;
  /** Position of the selected frame the strip is centred on. */
  readonly centre: number;
  /** Position currently shown in the main view. */
  readonly current: number;
  readonly radius: number;
  readonly onPick: (position: number) => void;
  /** How likely each position is the contact frame (a suggested touch's ranked frames), shown on its thumbnail. */
  readonly probabilities?: ReadonlyMap<number, number>;
}

function offsetLabel(offset: number): string {
  if (offset === 0) return 'Selected';
  return offset > 0 ? `+${offset}` : String(offset);
}

/**
 * Thumbnails of the frames just before and after the selected frame, for
 * judging the moment of contact. Shows the real time gap from the selected
 * frame, which is not constant for variable-frame-rate video.
 */
export function ContactStrip({
  videoId,
  timeline,
  centre,
  current,
  radius,
  onPick,
  probabilities,
}: ContactStripProps) {
  const positions = contactWindow(centre, radius, timeline.pts.length);
  const centreTime = timeline.times[centre];

  return (
    <section className="contact-strip" aria-label="Contact-frame inspection">
      <ol>
        {positions.map((p) => {
          const offset = p - centre;
          const deltaMs = Math.round((timeline.times[p] - centreTime) * 1000);
          const classes = ['contact-strip__frame'];
          if (offset === 0) classes.push('contact-strip__frame--selected');
          if (p === current) classes.push('contact-strip__frame--current');
          const probability = probabilities?.get(p);
          return (
            <li key={p}>
              <button
                type="button"
                className={classes.join(' ')}
                aria-current={p === current ? 'true' : undefined}
                aria-label={`Show frame ${p + 1} (${offsetLabel(offset)})`}
                onClick={() => onPick(p)}
              >
                <img
                  src={frameThumbnailUrl(videoId, timeline.pts[p])}
                  alt=""
                  loading="lazy"
                  draggable={false}
                />
                <span className="contact-strip__offset">{offsetLabel(offset)}</span>
                {probability !== undefined ? (
                  <span className="contact-strip__probability">{`${Math.round(probability * 100)}%`}</span>
                ) : null}
                <span className="contact-strip__time">{formatClock(timeline.times[p])}</span>
                <span className="contact-strip__delta">
                  {offset === 0 ? 'PTS ' + timeline.pts[p] : `${deltaMs > 0 ? '+' : ''}${deltaMs} ms`}
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
