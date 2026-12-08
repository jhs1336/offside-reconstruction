import type { CalibrationLineInput, PitchLine } from './calibration-api';

interface DrawnLinesOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly lines: readonly CalibrationLineInput[];
  readonly templateLines: readonly PitchLine[];
  readonly activeId: string | null;
  /** Drawn lines the fit rejected as inconsistent. */
  readonly rejected: ReadonlySet<string>;
  /** A line being drawn: its first end, and the cursor. */
  readonly draft: { readonly start: { x: number; y: number }; readonly end: { x: number; y: number } | null } | null;
}

/** The lines drawn over painted lines, and the one being drawn, in source pixels. */
export function DrawnLinesOverlay({
  width,
  height,
  lines,
  templateLines,
  activeId,
  rejected,
  draft,
}: DrawnLinesOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const names = new Map(templateLines.map((l) => [l.id, l.name]));
  return (
    <svg
      className="calibration-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="drawn-lines"
    >
      {lines.map((l, i) => {
        const classes = ['drawn-line'];
        if (l.line_id === activeId) classes.push('drawn-line--active');
        if (rejected.has(l.line_id)) classes.push('drawn-line--rejected');
        return (
          <g key={l.line_id} className={classes.join(' ')} data-line={l.line_id}>
            <title>{names.get(l.line_id) ?? l.line_id}</title>
            <line x1={l.u1} y1={l.v1} x2={l.u2} y2={l.v2} strokeWidth={2.2 * unit} />
            <circle cx={l.u1} cy={l.v1} r={3 * unit} />
            <circle cx={l.u2} cy={l.v2} r={3 * unit} />
            <text x={(l.u1 + l.u2) / 2 + 5 * unit} y={(l.v1 + l.v2) / 2 - 5 * unit} fontSize={12 * unit}>
              {`L${i + 1}`}
            </text>
          </g>
        );
      })}
      {draft ? (
        <g className="drawn-line drawn-line--draft">
          <circle cx={draft.start.x} cy={draft.start.y} r={3.5 * unit} />
          {draft.end ? (
            <line
              x1={draft.start.x}
              y1={draft.start.y}
              x2={draft.end.x}
              y2={draft.end.y}
              strokeWidth={1.6 * unit}
              strokeDasharray={`${6 * unit} ${4 * unit}`}
            />
          ) : null}
        </g>
      ) : null}
    </svg>
  );
}
