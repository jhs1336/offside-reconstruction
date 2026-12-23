/** The pitch on the footage: the fitted lines, the corners that can be taken hold of, and what the user placed.
 * Hidden, only what is pointed at in the list or on the map, or picked, is drawn. */
import type { P2 } from '../pitch';
import { framePath } from '../pitch';
import type { WorkProps } from './work';

const BLUE = '#58a6ff';
const GREEN = '#7ee0a1';
const UNNAMED = '#ffcf70';
const MISSED = '#ff9a8d';

export function PitchLines({ work, u }: WorkProps & { readonly u: number }) {
  const { pitch, map, lit, tool, linesHidden } = work;
  const found = new Set(pitch.fit?.found.map((f) => f.id));
  const inHand = linesHidden ? undefined : tool?.id === 'line' || tool?.id === 'corner' ? tool.is : undefined;
  const corner = pitch.corners.find((c) => c.id === (lit ?? inHand));
  return (
    <g fill="none" strokeLinecap="round">
      {map === null ? null : pitch.markings.map((m) => {
        const d = framePath(map, m.points);
        if (!d) return null;
        const on = lit === m.id || inHand === m.id;
        if (linesHidden && !on) return null;
        return (
          <g key={m.id} opacity={found.size > 0 && !found.has(m.id) && !on ? 0.4 : 1}>
            <path d={d} stroke="#000" strokeOpacity={0.4} strokeWidth={(on ? 6 : 4) * u} />
            <path d={d} stroke={on ? '#fff' : BLUE} strokeWidth={(on ? 3 : 1.75) * u} />
          </g>
        );
      })}
      {pitch.corners.map((c) => {
        if (c.px === null || pitch.isDrawn(c.id)) return null;
        const on = c === corner;
        if (linesHidden && !on) return null;
        return (
          <g key={c.id}>
            <circle cx={c.px[0]} cy={c.px[1]} r={(on ? 7 : 4) * u} stroke="#000" strokeOpacity={0.45} strokeWidth={(on ? 5 : 3.5) * u} />
            <circle cx={c.px[0]} cy={c.px[1]} r={(on ? 7 : 4) * u} fill={BLUE} fillOpacity={0.25} stroke={on ? '#fff' : BLUE} strokeWidth={(on ? 2.25 : 1.5) * u} />
          </g>
        );
      })}
      {pitch.drawn.map((d, i) => {
        const missed = d.is !== null && pitch.fit?.missed.has(d.is);
        const colour = d.is === null ? UNNAMED : missed ? MISSED : GREEN;
        const on = d.n === pitch.picked || (d.is !== null && d.is === lit);
        if (linesHidden && !on) return null;
        const thick = (on ? 3 : 2) * u;
        const ends: readonly P2[] = d.kind === 'line' ? [d.from, d.to] : [d.from];
        const fitted = d.kind === 'point' ? (pitch.corners.find((c) => c.id === d.is)?.px ?? null) : null;
        return (
          <g key={d.n}>
            {d.kind === 'line' ? (
              <>
                <line x1={d.from[0]} y1={d.from[1]} x2={d.to[0]} y2={d.to[1]} stroke="#000" strokeOpacity={0.45} strokeWidth={thick + 2.5 * u} />
                <line x1={d.from[0]} y1={d.from[1]} x2={d.to[0]} y2={d.to[1]} stroke={colour} strokeWidth={thick} />
              </>
            ) : null}
            {/* From where it was placed to where the fit has it. */}
            {fitted ? <line x1={d.from[0]} y1={d.from[1]} x2={fitted[0]} y2={fitted[1]} stroke={MISSED} strokeWidth={1.5 * u} /> : null}
            {ends.map((p, k) => (
              <g key={k}>
                <circle cx={p[0]} cy={p[1]} r={(on ? 6 : 4.5) * u} stroke="#000" strokeOpacity={0.45} strokeWidth={4 * u} />
                <circle cx={p[0]} cy={p[1]} r={(on ? 6 : 4.5) * u} fill={colour} fillOpacity={0.25} stroke={on ? '#fff' : colour} strokeWidth={2 * u} />
              </g>
            ))}
            <text x={ends.at(-1)![0] + 9 * u} y={ends.at(-1)![1] - 8 * u} fill={colour} stroke="#000" strokeOpacity={0.6} strokeWidth={3 * u} paintOrder="stroke" fontSize={12 * u} fontWeight={700}>{i + 1}</text>
          </g>
        );
      })}
    </g>
  );
}
