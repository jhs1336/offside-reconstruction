import { useState } from 'react';
import {
  HYBRID_TERMS,
  PROMPT_LABEL,
  type BodyModelEntry,
  type BodyPeople,
  type FrameHybrid,
  type HybridTerm,
  type PersonHybrid,
  type PromptMode,
  type ReconstructOptions,
} from './bodies-api';
import { fixed, median } from './skeleton-summary';

const TERM_LABEL: Record<HybridTerm, string> = {
  reprojection: 'Reprojection',
  ground: 'Ground contact and position',
  stature: 'Height prior',
  upright: 'Upright trunk',
  pose: 'Stay near the model’s pose',
};

const signed = (v: number, digits = 2, unit = '') => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}${unit}`;

/** One line on approach C's whole fit. */
export function hybridSummary(result: FrameHybrid): string {
  const ps = result.people;
  const med = (f: (p: PersonHybrid) => number | null) => median(ps.flatMap((p) => (f(p) === null ? [] : [f(p) as number])));
  const px0 = med((p) => p.start.reprojection_median_px);
  const px1 = med((p) => p.reprojection.median_px);
  const g0 = med((p) => p.start.ground_offset_m);
  const g1 = med((p) => p.placement.ground_offset_m);
  const iou0 = med((p) => p.start.silhouette_iou);
  const iou1 = med((p) => p.silhouette_iou);
  const moved = med((p) => p.correction.moved_m);
  const noted = ps.filter((p) => p.notes.length > 0).length;
  return (
    `${ps.length} bod${ps.length === 1 ? 'y' : 'ies'} by ${result.model.name}, fitted in ${result.fit_elapsed_s.toFixed(1)} s ` +
    `(${result.elapsed_s.toFixed(1)} s in all)${result.prompts.landmark_model ? ` to ${result.prompts.landmark_model}` : ' (no 2D landmarks)'}. ` +
    `Medians, start (A) → fitted: ${fixed(px0, 1)} → ${fixed(px1, 1, ' px')} off the 2D landmarks; feet ${fixed(g0, 2)} → ` +
    `${fixed(g1, 2, ' m')} from the ground position; silhouette IoU ${fixed(iou0, 2)} → ${fixed(iou1, 2)}; ` +
    `bodies moved ${fixed(moved, 2, ' m')}.${noted ? ` ${noted} with a note (see each person).` : ''} ` +
    (result.settings.offsets_model
      ? `2D landmarks moved to the body model’s definitions (offsets measured for ${result.settings.offsets_model}).`
      : '2D landmarks as given.') +
    sequenceSummary(result)
  );
}

/** What the fit over neighbouring frames did, or why there was none. */
export function sequenceSummary(result: FrameHybrid): string {
  const s = result.sequence;
  if (!s) return '';
  if (!s.used) return ` Incident frame alone: ${s.reason ?? 'no neighbouring frames.'}`;
  const ps = result.people.flatMap((p) => (p.sequence ? [p.sequence] : []));
  const med = (f: (q: NonNullable<PersonHybrid['sequence']>) => number | null) =>
    median(ps.flatMap((q) => (f(q) === null ? [] : [f(q) as number])));
  return (
    ` Fitted over ±${s.frames} frames (${s.frames_read} read, ${s.bodies} more bodies, 2D by ${s.landmark_model ?? '—'}), ` +
    `one height per person; medians, A frame by frame → fitted: pose jitter ${fixed(med((q) => q.pose_accel_start), 0)} → ` +
    `${fixed(med((q) => q.pose_accel), 0, ' m/s²')}, body ${fixed(med((q) => q.root_accel_start), 0)} → ` +
    `${fixed(med((q) => q.root_accel), 0, ' m/s²')}.`
  );
}

/** Approach C's options: the body model, prompts, people, mask and the energy's weights. */
export function HybridOptions({
  busy,
  models,
  again,
  onReconstruct,
}: {
  readonly busy: boolean;
  readonly models: readonly BodyModelEntry[] | null;
  readonly again: boolean;
  readonly onReconstruct: (options: ReconstructOptions) => void;
}) {
  const [model, setModel] = useState<string>('');
  const [prompts, setPrompts] = useState<PromptMode>('worst');
  const [people, setPeople] = useState<BodyPeople>('all');
  const [mask, setMask] = useState(true);
  const [offsets, setOffsets] = useState<'measured' | 'none'>('measured');
  const [frames, setFrames] = useState(0);
  const [weights, setWeights] = useState<Record<HybridTerm, number>>({
    reprojection: 1,
    ground: 1,
    stature: 1,
    upright: 1,
    pose: 1,
  });
  const chosen = model || (models?.find((m) => m.default)?.name ?? '');
  const entry = models?.find((m) => m.name === chosen) ?? null;
  return (
    <>
      {entry !== null && !entry.available ? (
        <p className="detection__warning" role="note">
          {entry.reason}
        </p>
      ) : null}
      <div className="bodies__options">
        <label>
          Model{' '}
          <select value={chosen} onChange={(e) => setModel(e.target.value)} aria-label="Body model">
            {(models ?? []).map((m) => (
              <option key={m.name} value={m.name}>
                {m.name}
                {m.installed ? '' : ' (not downloaded)'}
              </option>
            ))}
          </select>
        </label>
        <label>
          Landmark clicks{' '}
          <select value={prompts} onChange={(e) => setPrompts(e.target.value as PromptMode)} aria-label="Landmark clicks">
            {(Object.keys(PROMPT_LABEL) as PromptMode[]).map((k) => (
              <option key={k} value={k}>
                {PROMPT_LABEL[k]}
              </option>
            ))}
          </select>
        </label>
        <label>
          People{' '}
          <select value={people} onChange={(e) => setPeople(e.target.value as BodyPeople)} aria-label="People">
            <option value="all">Everyone in the scene</option>
            <option value="roles">Passer, attackers and defenders</option>
          </select>
        </label>
        <label>
          2D landmark definitions{' '}
          <select value={offsets} onChange={(e) => setOffsets(e.target.value as 'measured' | 'none')} aria-label="2D landmark definitions">
            <option value="measured">Moved to the body model’s (measured offsets)</option>
            <option value="none">As the 2D model gives them</option>
          </select>
        </label>
        <label>
          Neighbouring frames{' '}
          <select value={frames} onChange={(e) => setFrames(Number(e.target.value))} aria-label="Neighbouring frames">
            <option value={0}>None: the incident frame alone</option>
            <option value={2}>±2 frames (slower)</option>
            <option value={4}>±4 frames (slower)</option>
            <option value={8}>±8 frames (slowest)</option>
          </select>
        </label>
        <label>
          <input type="checkbox" checked={mask} onChange={(e) => setMask(e.target.checked)} /> Give the person’s mask
        </label>
        <fieldset className="bodies__weights">
          <legend>Weights of the energy</legend>
          {HYBRID_TERMS.map((t) => (
            <label key={t}>
              {TERM_LABEL[t]}{' '}
              <input
                type="number"
                min={0}
                max={100}
                step={0.1}
                value={weights[t]}
                aria-label={`Weight: ${TERM_LABEL[t]}`}
                onChange={(e) => setWeights((w) => ({ ...w, [t]: Math.max(0, Number(e.target.value) || 0) }))}
              />
            </label>
          ))}
        </fieldset>
      </div>
      <div className="selection__actions">
        <button
          type="button"
          disabled={busy || (entry !== null && !entry.available)}
          onClick={() =>
            onReconstruct({
              model: chosen || undefined,
              prompts,
              people,
              mask,
              offsets,
              frames,
              w_reprojection: weights.reprojection,
              w_ground: weights.ground,
              w_stature: weights.stature,
              w_upright: weights.upright,
              w_pose: weights.pose,
            })
          }
        >
          {again ? 'Fit again' : 'Reconstruct and fit the bodies'}
        </button>
        {busy ? (
          <span role="status">
            {frames > 0 ? 'Reading the neighbouring frames, reconstructing and fitting…' : 'Reconstructing and fitting…'}
          </span>
        ) : null}
      </div>
    </>
  );
}

/** Approach C's checks of one person: the start (A) beside the fit, and what moved. */
export function HybridDetails({ person }: { readonly person: PersonHybrid }) {
  const s = person.start;
  const p = person.placement;
  const c = person.correction;
  const rows: [string, string, string][] = [
    ['Height', fixed(s.stature_m, 2, ' m'), `${fixed(p.stature_m, 2, ' m')} ± ${fixed(p.stature_sigma_m, 2, ' m')}`],
    ['From ground position', fixed(s.ground_offset_m, 2, ' m'), fixed(p.ground_offset_m, 2, ' m')],
    ['Lowest point', fixed(s.lowest_m, 2, ' m'), fixed(p.lowest_m, 2, ' m')],
    ['Trunk lean', fixed(s.trunk_lean_deg, 0, '°'), fixed(p.trunk_lean_deg, 0, '°')],
    ['Off the 2D landmarks', fixed(s.reprojection_median_px, 1, ' px'), fixed(person.reprojection.median_px, 1, ' px')],
    ['Silhouette IoU', fixed(s.silhouette_iou, 2), fixed(person.silhouette_iou, 2)],
    ['Energy', fixed(s.energy, 1), fixed(person.energy, 1)],
  ];
  return (
    <div className="bodies__person" aria-label={`Fitted body of ${person.key}`}>
      <h4>{person.key}</h4>
      <table className="bodies__compare">
        <thead>
          <tr>
            <th scope="col" />
            <th scope="col">Start (A)</th>
            <th scope="col">Fitted (C)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, a, b]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{a}</td>
              <td>{b}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h5>What the fit changed</h5>
      <dl className="bodies__facts">
        <dt>Moved</dt>
        <dd>
          {c.moved_m.toFixed(2)} m ({signed(c.along_ray_m)} m along the camera ray); size ×{c.scale.toFixed(3)}
        </dd>
        <dt>Turned</dt>
        <dd>
          {c.rotation_deg.toFixed(0)}° (facing {signed(c.facing_deg, 0, '°')}, lean {c.tilt_deg.toFixed(0)}°)
        </dd>
        <dt>Pose</dt>
        <dd>
          landmarks moved {c.pose_median_m.toFixed(2)} m (median), most {c.pose_max_landmark.replace(/_/g, ' ')}{' '}
          {c.pose_max_m.toFixed(2)} m; joints {c.pose_rms_deg.toFixed(1)}° rms, at most {c.pose_max_deg.toFixed(0)}°
        </dd>
        <dt>Placed</dt>
        <dd>
          ± {fixed(p.depth_sigma_m, 2, ' m')} along the camera ray, ± {fixed(p.position_sigma_m, 2, ' m')} on the pitch
          {p.ground_method ? ` (ground position from ${p.ground_method})` : ''}
        </dd>
        <dt>Clicks</dt>
        <dd>{person.clicks.length ? person.clicks.join(', ') : (person.prompt_note ?? 'none')}</dd>
        {person.sequence ? (
          <>
            <dt>Frames</dt>
            <dd>
              {person.sequence.frames.length} fitted together ({person.sequence.frames[0]}–
              {person.sequence.frames[person.sequence.frames.length - 1]}); one height {person.sequence.stature_m.toFixed(2)} m, where
              A frame by frame gave {person.sequence.per_frame_stature_m.toFixed(2)} ± {person.sequence.per_frame_stature_sd_m.toFixed(2)} m
            </dd>
            <dt>Jitter</dt>
            <dd>
              pose {fixed(person.sequence.pose_accel_start, 0)} → {fixed(person.sequence.pose_accel, 0, ' m/s²')}, body{' '}
              {fixed(person.sequence.root_accel_start, 0)} → {fixed(person.sequence.root_accel, 0, ' m/s²')} (A frame by frame →
              fitted; medians)
            </dd>
          </>
        ) : null}
      </dl>
      <h5>Energy (weighted), start → fitted</h5>
      <dl className="bodies__facts">
        {HYBRID_TERMS.map((t) => (
          <div key={t} className="bodies__term">
            <dt>{TERM_LABEL[t]}</dt>
            <dd>
              {fixed(s.energies[t], 1)} → {fixed(person.energies[t], 1)}
            </dd>
          </div>
        ))}
      </dl>
      {person.notes.map((n) => (
        <p key={n} className="detection__warning" role="note">
          {n}
        </p>
      ))}
    </div>
  );
}
