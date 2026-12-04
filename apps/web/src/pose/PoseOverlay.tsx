import { BONES, sideColour, type PersonLandmarks } from './pose-api';

interface PoseOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly landmarks: readonly string[];
  readonly people: readonly PersonLandmarks[];
  /** At or above: seen (solid). Below: drawn faint and dashed when `showUnseen`. */
  readonly threshold: number;
  readonly showUnseen?: boolean;
  readonly selected?: string | null;
}

/**
 * Each person's body landmarks as a stick figure: left side orange, right
 * side blue. Landmarks the model is unsure of are hidden, or drawn faint and
 * dashed. A person whose landmarks may belong to someone else (`doubtful`)
 * is drawn dashed red.
 */
export function PoseOverlay({ width, height, landmarks, people, threshold, showUnseen = false, selected = null }: PoseOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const index = new Map(landmarks.map((name, i) => [name, i]));
  return (
    <svg className="pose-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-label="Body landmarks" role="img">
      {people.map((p) => {
        const doubtful = p.association.status === 'doubtful';
        const picked = selected === p.id;
        const at = (name: string) => {
          const i = index.get(name);
          const q = i === undefined ? null : p.points[i];
          if (q === null || q === undefined) return null;
          const seen = q[2] >= threshold;
          return seen || showUnseen ? { u: q[0], v: q[1], seen } : null;
        };
        return (
          <g key={p.id} data-testid="pose-person" data-status={p.association.status} opacity={selected === null || picked ? 1 : 0.55}>
            {BONES.map(([a, b]) => {
              const pa = at(a);
              const pb = at(b);
              if (pa === null || pb === null) return null;
              const seen = pa.seen && pb.seen;
              const colour = doubtful ? '#ff5c5c' : sideColour(a === 'neck' || a === 'pelvis' || a === 'nose' ? b : a);
              return (
                <line
                  key={`${a}-${b}`}
                  x1={pa.u}
                  y1={pa.v}
                  x2={pb.u}
                  y2={pb.v}
                  stroke={colour}
                  strokeWidth={(picked ? 1.4 : 1) * unit}
                  strokeOpacity={seen ? 1 : 0.45}
                  strokeDasharray={!seen || doubtful ? `${2 * unit} ${1.5 * unit}` : undefined}
                />
              );
            })}
            {landmarks.map((name) => {
              const q = at(name);
              if (q === null) return null;
              return (
                <circle
                  key={name}
                  cx={q.u}
                  cy={q.v}
                  r={(q.seen ? 1.3 : 0.9) * unit}
                  fill={q.seen ? (doubtful ? '#ff5c5c' : sideColour(name)) : 'none'}
                  stroke={doubtful ? '#ff5c5c' : sideColour(name)}
                  strokeWidth={0.5 * unit}
                  data-testid={q.seen ? 'pose-landmark' : 'pose-landmark-unseen'}
                />
              );
            })}
          </g>
        );
      })}
    </svg>
  );
}
