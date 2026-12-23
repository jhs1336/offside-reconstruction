/** What the developer tools draw over the incident's own frame. */
import { useMemo } from 'react';
import type { CalibrationValidation } from '../../calibration/calibration-api';
import { CLASS_COLOUR, isShown, maskPath } from '../../detection/detection';
import type { Work } from '../incident/work';
import { BAD, errorColour, GOOD, LEVEL, QUIET, WARN } from './colours';
import { Box, Catcher, Figure, Foothold, Label, path, type Px } from './draw';
import type { SlotProps } from './slots';
import { setDev, useDev, type Saved } from './store';
import { words } from './format';

const PINK = '#ff5c8a';
const CYAN = '#5ce1e6';

/** The grid and labels are as many as they are; the rest is drawn from the calibration's own check. */
function Pitch({ saved, u, width }: { readonly saved: Saved; readonly u: number; readonly width: number }) {
  const layers = useDev((s) => s.layers);
  const check = saved.check;
  const v: CalibrationValidation | null | undefined = check?.validation;
  if (!check) return null;
  const o = v?.overlay;
  const network = (v?.landmarks ?? []).filter((l) => l.source === 'network');
  return (
    <g fill="none">
      {layers.grid && o ? (
        <g stroke="#fff" strokeOpacity={0.4} strokeWidth={0.75 * u}>
          {o.world_grid.map((g) => g.polylines.map((line, i) => <path key={`${g.axis}${g.value_m} ${i}`} d={path(line)} />))}
          {o.grid_labels.map((l) => <Label key={`${l.x} ${l.z}`} x={l.u + 3 * u} y={l.v - 3 * u} u={u} colour="#fff">{l.x}, {l.z}</Label>)}
        </g>
      ) : null}
      {layers.goals ? (check.camera?.projected_goal_frames ?? []).map((g) => g.polylines.map((line, i) => <path key={`${g.marking_id} ${i}`} d={path(line)} stroke={WARN} strokeWidth={1.75 * u} />)) : null}
      {layers.detected && o ? (
        <>
          {o.detected_segments.map(([x1, y1, x2, y2], i) => <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={PINK} strokeWidth={1.75 * u} />)}
          {o.unexplained_points.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={2 * u} fill={WARN} />)}
        </>
      ) : null}
      {layers.residuals && o ? o.line_residuals.map((r, i) => <line key={i} x1={r.u} y1={r.v} x2={r.to_u} y2={r.to_v} stroke={errorColour(r.error_px, width)} strokeWidth={1.5 * u} />) : null}
      {layers.residuals ? (v?.landmarks ?? []).map((l) => (l.predicted_u === null || l.predicted_v === null ? null : (
        <line key={`${l.source} ${l.landmark_id}`} x1={l.u} y1={l.v} x2={l.predicted_u} y2={l.predicted_v} stroke={errorColour(l.error_px ?? 0, width)} strokeWidth={2 * u} />
      ))) : null}
      {layers.landmarks ? (
        <>
          {check.projected_landmarks.map((l) => <circle key={l.landmark_id} cx={l.u} cy={l.v} r={5 * u} stroke={CYAN} strokeWidth={1.25 * u}><title>{words(l.landmark_id)}</title></circle>)}
          {network.map((l) => (
            <g key={l.landmark_id} stroke={PINK} strokeWidth={1.75 * u}>
              <path d={`M${l.u - 4 * u} ${l.v - 4 * u}l${8 * u} ${8 * u}M${l.u - 4 * u} ${l.v + 4 * u}l${8 * u} ${-8 * u}`} />
              <title>{words(l.landmark_id)}, {Math.round(l.confidence * 100)}% sure</title>
            </g>
          ))}
        </>
      ) : null}
    </g>
  );
}

function Detections({ work, saved, u }: { readonly work: Work; readonly saved: Saved; readonly u: number }) {
  const layers = useDev((s) => s.layers);
  const score = useDev((s) => s.score);
  const result = saved.detections?.result ?? null;
  const masks = useMemo(() => (result === null || !layers.masks ? null : new Map(result.detections.flatMap((d) => (d.mask === null ? [] : [[d.id, maskPath(d.mask)] as const])))), [result, layers.masks]);
  if (result === null) return null;
  const on = result.detections.filter((d) => isShown(d, result.detector, score === null, score ?? 0.5));
  const off = layers.below ? result.detections.filter((d) => !on.includes(d)) : [];
  const label = (d: (typeof on)[number]) => `${words(d.class_name)} ${d.confidence.toFixed(2)}${d.source === 'corrected' ? ', set by hand' : ''}`;
  return (
    <>
      {masks !== null ? on.map((d) => (masks.has(d.id) ? <path key={d.id} d={masks.get(d.id)} fill={CLASS_COLOUR[d.class_name]} fillOpacity={0.42} /> : null)) : null}
      {off.map((d) => <Box key={d.id} box={d.box} u={u} colour={QUIET} dashed label={label(d)} />)}
      {layers.boxes ? on.map((d) => <Box key={d.id} box={d.box} u={u} colour={CLASS_COLOUR[d.class_name]} thick={d.id === work.current} label={label(d)} />) : null}
    </>
  );
}

function Landmarks({ saved, u }: { readonly saved: Saved; readonly u: number }) {
  const unsure = useDev((s) => s.layers.unsure === true);
  const result = saved.landmarks?.result ?? null;
  const people = useMemo(() => (result?.people ?? []).map((p) => ({
    id: p.id, doubtful: p.association.status === 'doubtful',
    at: new Map(p.points.flatMap((q, i) => {
      const faint = q !== null && q[2] < result!.model.confidence_threshold;
      return q === null || (faint && !unsure) ? [] : [[result!.model.landmarks[i], { at: [q[0], q[1]] as Px, faint }] as const];
    })),
  })), [result, unsure]);
  return <>{people.map((p) => <Figure key={p.id} at={p.at} u={u} colour={p.doubtful ? BAD : undefined} />)}</>;
}

/** Each joint of a body drawn back into the frame, and the landmark it should be on. */
function Reprojected({ work, u }: { readonly work: Work; readonly u: number }) {
  const r = work.scene3d?.reprojection ?? null;
  if (r === null) return null;
  const colour = { agrees: GOOD, off: WARN, far: BAD } as Readonly<Record<string, string>>;
  return (
    <g fill="none">
      {r.people.map((p) => (
        <g key={p.key} opacity={work.current === null || work.current === p.key || !r.people.some((q) => q.key === work.current) ? 1 : 0.4}>
          {p.points.map((q) => (q.predicted_px === null ? null : (
            <g key={q.name}>
              {q.observed_px !== null ? (
                <>
                  <line x1={q.observed_px[0]} y1={q.observed_px[1]} x2={q.predicted_px[0]} y2={q.predicted_px[1]} stroke={colour[q.status] ?? QUIET} strokeWidth={2 * u} />
                  <circle cx={q.observed_px[0]} cy={q.observed_px[1]} r={3 * u} stroke={colour[q.status] ?? QUIET} strokeWidth={1.25 * u} />
                </>
              ) : null}
              <circle cx={q.predicted_px[0]} cy={q.predicted_px[1]} r={2 * u} fill="#fff" stroke="#000" strokeOpacity={0.6} strokeWidth={0.75 * u}>
                <title>{words(q.name)}{q.error_px === null ? '' : `, ${q.error_px.toFixed(1)} px off`}</title>
              </circle>
            </g>
          )))}
          {p.key === work.current && p.box !== null ? ([['observed', undefined], ['predicted', `${4 * u} ${3 * u}`]] as const).map(([which, dash]) => {
            const [x0, y0, x1, y1] = p.box![which];
            return <rect key={which} x={x0} y={y0} width={x1 - x0} height={y1 - y0} stroke="#fff" strokeOpacity={0.7} strokeWidth={u} strokeDasharray={dash} />;
          }) : null}
        </g>
      ))}
      {r.ball?.observed_diameter_px ? <circle cx={r.ball.observed_px[0]} cy={r.ball.observed_px[1]} r={r.ball.observed_diameter_px / 2} stroke="#fff" strokeWidth={1.25 * u} /> : null}
      {r.ball?.predicted_px && r.ball.predicted_diameter_px ? <circle cx={r.ball.predicted_px[0]} cy={r.ball.predicted_px[1]} r={r.ball.predicted_diameter_px / 2} stroke={r.ball.verdict === 'inconsistent' ? BAD : GOOD} strokeWidth={1.5 * u} strokeDasharray={`${3 * u} ${2 * u}`} /> : null}
    </g>
  );
}

function Confidence({ work, u }: { readonly work: Work; readonly u: number }) {
  const result = work.bodyRecord?.result ?? null;
  return (
    <>
      {(result?.people ?? []).map((p) => {
        const level = new Map((p.summary?.landmarks ?? []).map((l) => [l.name, l]));
        return result!.landmarks.map((name, i) => {
          const [q, l] = [p.keypoints_image[i], level.get(name)];
          return q && l ? <circle key={`${p.key} ${name}`} cx={q[0]} cy={q[1]} r={3 * u} fill={l.level === 'low' ? 'none' : LEVEL[l.level]} stroke={LEVEL[l.level]} strokeWidth={1.25 * u}><title>{words(name)}: {l.confidence.toFixed(2)}{l.reason ? `, ${l.reason}` : ''}</title></circle> : null;
        });
      })}
    </>
  );
}

/** The labelled points of the frame, and the one being placed. */
export function Points({ work, u }: { readonly work: Work; readonly u: number }) {
  const point = useDev((s) => s.point);
  return (
    <>
      {(work.incident?.annotations.points ?? []).map((p) => (
        <g key={p.id}>
          <circle cx={p.x} cy={p.y} r={4 * u} fill="none" stroke={CYAN} strokeWidth={1.75 * u} />
          <Label x={p.x + 7 * u} y={p.y + 4 * u} u={u} colour={CYAN}>{p.label}</Label>
        </g>
      ))}
      {point !== null ? <circle cx={point[0]} cy={point[1]} r={5 * u} fill="none" stroke={WARN} strokeWidth={2 * u} /> : null}
    </>
  );
}

export function FrameLayers({ work, u }: SlotProps['footage']) {
  const layers = useDev((s) => s.layers);
  const saved = useDev((s) => s.saved);
  const picking = useDev((s) => s.picking);
  const preview = useDev((s) => s.preview);
  const { width, height } = work;
  return (
    <>
      {preview !== null ? <image href={preview} width={width} height={height} /> : null}
      <Pitch saved={saved} u={u} width={width} />
      {layers.masks || layers.boxes || layers.below ? <Detections work={work} saved={saved} u={u} /> : null}
      {layers.pose ? <Landmarks saved={saved} u={u} /> : null}
      {layers.reprojection ? <Reprojected work={work} u={u} /> : null}
      {layers.confidence ? <Confidence work={work} u={u} /> : null}
      {layers.feet ? (saved.ground?.result.positions ?? []).map((p) => <Foothold key={p.id} position={p} u={u} />) : null}
      {layers.points || picking === 'point' ? <Points work={work} u={u} /> : null}
      {picking === 'point' ? <Catcher width={width} height={height} onAt={(point) => setDev({ point })} /> : null}
    </>
  );
}
