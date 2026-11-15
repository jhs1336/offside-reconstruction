import pitchUrl from '../assets/pitch.png';
import type { Landmark, Marking, PitchDimensions } from './calibration-api';
import { DIAGRAM, pathData, pitchToDiagram } from './calibration';

interface PitchDiagramProps {
  readonly dimensions: PitchDimensions;
  readonly landmarks: readonly Landmark[];
  readonly markings: readonly Marking[];
  /** Landmark to highlight together with the markings that meet there. */
  readonly activeId: string | null;
  /** Placed landmarks, with the number shown on the frame. */
  readonly placed: ReadonlyMap<string, number>;
  /** Placed landmarks the fit rejected as outliers. */
  readonly rejected: ReadonlySet<string>;
  readonly onSelect: (landmarkId: string) => void;
}

/**
 * The pitch diagram with every landmark drawn on it. The SVG uses the
 * image's own pixel grid, so landmarks line up with the painted markings.
 */
export function PitchDiagram({
  dimensions,
  landmarks,
  markings,
  activeId,
  placed,
  rejected,
  onSelect,
}: PitchDiagramProps) {
  const active = landmarks.find((l) => l.id === activeId) ?? null;
  const highlighted = new Set(active?.lines ?? []);
  const toDiagram = (x: number, z: number) => pitchToDiagram(x, z, dimensions);

  return (
    <div className="pitch-diagram">
      <img src={pitchUrl} alt="Pitch diagram" draggable={false} />
      <svg
        viewBox={`0 0 ${DIAGRAM.width} ${DIAGRAM.height}`}
        preserveAspectRatio="none"
        role="group"
        aria-label="Pitch landmarks"
      >
        {markings
          .filter((m) => highlighted.has(m.id))
          .map((m) => (
            <path
              key={m.id}
              className="pitch-diagram__line"
              data-marking={m.id}
              d={pathData(m.points.map(([x, z]) => toDiagram(x, z)))}
            />
          ))}
        {landmarks.map((l) => {
          const [cx, cy] = toDiagram(l.x, l.z);
          const number = placed.get(l.id);
          const classes = ['pitch-diagram__landmark'];
          if (number !== undefined) classes.push('pitch-diagram__landmark--placed');
          if (rejected.has(l.id)) classes.push('pitch-diagram__landmark--rejected');
          if (l.id === activeId) classes.push('pitch-diagram__landmark--active');
          if (l.approximate) classes.push('pitch-diagram__landmark--approximate');
          return (
            <g
              key={l.id}
              className={classes.join(' ')}
              data-landmark={l.id}
              onClick={() => onSelect(l.id)}
            >
              <title>
                {l.approximate ? `${l.name}: hard to place exactly, use other points if possible` : l.name}
              </title>
              <circle cx={cx} cy={cy} r={l.id === activeId ? 13 : 8} />
              {number !== undefined ? (
                <text x={cx + 12} y={cy - 12}>
                  {number}
                </text>
              ) : null}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
