import pitchUrl from '../assets/pitch.png';
import type { Landmark, Marking, PitchDimensions, PitchLine } from './calibration-api';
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
  /**
   * Drawing lines: the straight lines are shown and clicked instead of the
   * landmarks. `drawnLines` maps each drawn line to its number.
   */
  readonly lineMode?: boolean;
  readonly lines?: readonly PitchLine[];
  readonly activeLineId?: string | null;
  readonly drawnLines?: ReadonlyMap<string, number>;
  readonly rejectedLines?: ReadonlySet<string>;
  readonly onSelectLine?: (lineId: string) => void;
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
  lineMode = false,
  lines = [],
  activeLineId = null,
  drawnLines = new Map<string, number>(),
  rejectedLines = new Set<string>(),
  onSelectLine,
}: PitchDiagramProps) {
  const active = landmarks.find((l) => l.id === activeId) ?? null;
  const highlighted = new Set(lineMode ? [] : (active?.lines ?? []));
  const toDiagram = (x: number, z: number) => pitchToDiagram(x, z, dimensions);

  return (
    <div className="pitch-diagram">
      <img src={pitchUrl} alt="Pitch diagram" draggable={false} />
      <svg
        viewBox={`0 0 ${DIAGRAM.width} ${DIAGRAM.height}`}
        preserveAspectRatio="none"
        role="group"
        aria-label={lineMode ? 'Pitch lines' : 'Pitch landmarks'}
      >
        {lineMode
          ? lines.map((l) => {
              const d = pathData([toDiagram(l.a[0], l.a[1]), toDiagram(l.b[0], l.b[1])]);
              const number = drawnLines.get(l.id);
              const classes = ['pitch-diagram__straight'];
              if (number !== undefined) classes.push('pitch-diagram__straight--drawn');
              if (rejectedLines.has(l.id)) classes.push('pitch-diagram__straight--rejected');
              if (l.id === activeLineId) classes.push('pitch-diagram__straight--active');
              const [mx, my] = toDiagram((l.a[0] + l.b[0]) / 2, (l.a[1] + l.b[1]) / 2);
              return (
                <g key={l.id} className={classes.join(' ')} data-line={l.id} onClick={() => onSelectLine?.(l.id)}>
                  <title>{l.name}</title>
                  <path className="pitch-diagram__hit" d={d} />
                  <path className="pitch-diagram__stroke" d={d} />
                  {number !== undefined ? (
                    <text x={mx + 8} y={my - 8}>
                      {`L${number}`}
                    </text>
                  ) : null}
                </g>
              );
            })
          : null}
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
        {(lineMode ? [] : landmarks).map((l) => {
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
