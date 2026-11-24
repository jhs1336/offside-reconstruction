import type { MouseEvent as ReactMouseEvent } from 'react';
import type { CameraTrack, FrameSource, KeyframeStatus } from './camera-track-api';

interface ShotStripProps {
  readonly track: CameraTrack;
  /** Video frame index shown in the main view. */
  readonly current: number;
  readonly onPick: (frameIndex: number) => void;
}

const SOURCE_CLASS: Readonly<Record<FrameSource, string>> = {
  keyframe: 'shot-strip__source--keyframe',
  tracked: 'shot-strip__source--tracked',
  extrapolated: 'shot-strip__source--extrapolated',
  interpolated: 'shot-strip__source--interpolated',
};

const KEYFRAME_CLASS: Readonly<Record<KeyframeStatus, string>> = {
  used: 'shot-strip__keyframe--used',
  rejected: 'shot-strip__keyframe--rejected',
  unreliable: 'shot-strip__keyframe--unreliable',
  failed: 'shot-strip__keyframe--failed',
};

const H = 60;
const SHOT_Y = 4;
const SHOT_H = 10;
const SOURCE_Y = 16;
const SOURCE_H = 6;
const ZOOM_TOP = 26;
const ZOOM_BOTTOM = 52;

/**
 * The examined window at a glance: its shots (only the incident's is
 * tracked) and the changes between them, how each frame's camera was found,
 * the keyframes, and the focal length through the shot (higher is zoomed
 * in). Click to show a frame.
 */
export function ShotStrip({ track, current, onPick }: ShotStripProps) {
  const [first, last] = track.window;
  const span = Math.max(last - first + 1, 1);
  const x = (index: number) => index - first;
  const focals = track.frames.map((f) => f.focal_px);
  const lo = Math.min(...focals);
  const hi = Math.max(...focals);
  const zoomY = (f: number) =>
    hi - lo < 1e-6 ? (ZOOM_TOP + ZOOM_BOTTOM) / 2 : ZOOM_BOTTOM - ((f - lo) / (hi - lo)) * (ZOOM_BOTTOM - ZOOM_TOP);
  const zoomPath = track.frames
    .map((f, i) => `${i === 0 ? 'M' : 'L'}${(x(f.index) + 0.5).toFixed(2)} ${zoomY(f.focal_px).toFixed(2)}`)
    .join(' ');

  const pick = (event: ReactMouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const frame = first + Math.floor(((event.clientX - rect.left) / rect.width) * span);
    onPick(Math.min(Math.max(frame, first), last));
  };

  return (
    <figure className="shot-strip">
      <svg
        viewBox={`0 0 ${span} ${H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label="Shots, keyframes and zoom through the examined window"
        onClick={pick}
      >
        {track.shots.map((s) => (
          <rect
            key={s.first_frame}
            className={s.analysed ? 'shot-strip__shot shot-strip__shot--analysed' : 'shot-strip__shot'}
            x={x(s.first_frame)}
            y={SHOT_Y}
            width={s.last_frame - s.first_frame + 1}
            height={SHOT_H}
          >
            <title>
              {s.analysed
                ? `Incident's shot, frames ${s.first_frame}-${s.last_frame}: tracked`
                : `Another shot, frames ${s.first_frame}-${s.last_frame}: not tracked`}
            </title>
          </rect>
        ))}
        {track.boundaries.map((b) => (
          <rect
            key={`b${b.first_frame}`}
            className={`shot-strip__boundary shot-strip__boundary--${b.kind}`}
            x={x(b.last_frame) + 1}
            y={0}
            width={Math.max(b.first_frame - b.last_frame - 1, 0.6)}
            height={H}
          >
            <title>{b.kind === 'cut' ? `Cut at frame ${b.first_frame}` : `Transition, frames ${b.last_frame}-${b.first_frame}`}</title>
          </rect>
        ))}
        {track.frames.map((f) => (
          <rect
            key={f.index}
            className={`shot-strip__source ${SOURCE_CLASS[f.source]}`}
            x={x(f.index)}
            y={SOURCE_Y}
            width={1}
            height={SOURCE_H}
          />
        ))}
        {track.frames.length > 1 ? <path className="shot-strip__zoom" d={zoomPath} /> : null}
        {track.keyframes.map((k) => (
          <rect
            key={`k${k.index}`}
            className={`shot-strip__keyframe ${KEYFRAME_CLASS[k.status]}`}
            x={x(k.index)}
            y={ZOOM_BOTTOM + 2}
            width={Math.max(span / 200, 1)}
            height={H - ZOOM_BOTTOM - 2}
          >
            <title>{`Keyframe ${k.index} (${k.reason.replaceAll('_', ' ')}): ${k.status}`}</title>
          </rect>
        ))}
        {track.incident_frame !== null ? (
          <rect className="shot-strip__incident" x={x(track.incident_frame)} y={0} width={1} height={H} />
        ) : null}
        <rect className="shot-strip__current" x={x(current)} y={0} width={Math.max(span / 300, 1)} height={H} />
      </svg>
      <figcaption className="shot-strip__legend">
        <span className="shot-strip__key shot-strip__key--analysed">incident&apos;s shot</span>
        <span className="shot-strip__key shot-strip__key--other">other shots (not tracked)</span>
        <span className="shot-strip__key shot-strip__key--keyframe">keyframe</span>
        <span className="shot-strip__key shot-strip__key--tracked">tracked</span>
        <span className="shot-strip__key shot-strip__key--extrapolated">one side only</span>
        <span className="shot-strip__key shot-strip__key--interpolated">interpolated</span>
        <span className="shot-strip__key shot-strip__key--zoom">focal length (zoom)</span>
      </figcaption>
    </figure>
  );
}
