import { useState } from 'react';
import {
  ENERGY_TERMS,
  type BodyPeople,
  type EnergyTerm,
  type PersonSkeleton,
  type ReconstructOptions,
} from './bodies-api';
import { fixed } from './skeleton-summary';


/** A joint is drawn thin (and listed here) when it was not seen or is not pinned down: as the backend's mannequin. */
const UNCERTAIN_M = 0.15;

const WINDOWS = [0, 1, 3, 5] as const;

const TERM_LABEL: Record<EnergyTerm, string> = {
  reprojection: 'Reprojection',
  bone: 'Bone lengths',
  ground: 'Ground contact',
  pose: 'Joint limits and pose',
  temporal: 'Temporal',
};

/** Approach B's options: the window, the hypotheses and the energy's weights. */
export function SkeletonOptions({
  busy,
  people,
  onPeople,
  onReconstruct,
  again,
}: {
  readonly busy: boolean;
  readonly people: BodyPeople;
  readonly onPeople: (people: BodyPeople) => void;
  readonly onReconstruct: (options: ReconstructOptions) => void;
  readonly again: boolean;
}) {
  const [window, setWindow] = useState<number>(3);
  const [hypotheses, setHypotheses] = useState(true);
  const [proportions, setProportions] = useState<'measured' | 'template'>('measured');
  const [weights, setWeights] = useState<Record<EnergyTerm, number>>({
    reprojection: 1,
    bone: 1,
    ground: 1,
    pose: 1,
    temporal: 1,
  });
  return (
    <>
      <div className="bodies__options">
        <label>
          Neighbouring frames{' '}
          <select value={window} onChange={(e) => setWindow(Number(e.target.value))} aria-label="Neighbouring frames">
            {WINDOWS.map((w) => (
              <option key={w} value={w}>
                {w === 0 ? 'None (incident frame alone)' : `${w} each side`}
              </option>
            ))}
          </select>
        </label>
        <label>
          People{' '}
          <select value={people} onChange={(e) => onPeople(e.target.value as BodyPeople)} aria-label="People">
            <option value="all">Everyone in the scene</option>
            <option value="roles">Passer, attackers and defenders</option>
          </select>
        </label>
        <label>
          Bone proportions{' '}
          <select
            value={proportions}
            onChange={(e) => setProportions(e.target.value as 'measured' | 'template')}
            aria-label="Bone proportions"
          >
            <option value="measured">Measured for the 2D model</option>
            <option value="template">Template (anthropometric)</option>
          </select>
        </label>
        <label>
          <input type="checkbox" checked={hypotheses} onChange={(e) => setHypotheses(e.target.checked)} /> Look for other
          solutions (depth flips, left/right swaps)
        </label>
        <fieldset className="bodies__weights">
          <legend>Weights of the energy</legend>
          {ENERGY_TERMS.map((t) => (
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
          disabled={busy}
          onClick={() =>
            onReconstruct({
              people,
              window,
              hypotheses,
              proportions,
              w_reprojection: weights.reprojection,
              w_bone: weights.bone,
              w_ground: weights.ground,
              w_pose: weights.pose,
              w_temporal: weights.temporal,
            })
          }
        >
          {again ? 'Fit again' : 'Fit the skeletons'}
        </button>
        {busy ? <span role="status">Fitting…</span> : null}
      </div>
    </>
  );
}

/** Approach B's checks of one person. */
export function SkeletonDetails({ person }: { readonly person: PersonSkeleton }) {
  const p = person.placement;
  const r = person.reprojection;
  const uncertain = person.joints.filter(
    (j) => j.evidence === 'prior' || j.ambiguity_m > UNCERTAIN_M || (j.pose_sigma_m ?? Infinity) > UNCERTAIN_M,
  );
  const seen = person.joints.filter((j) => j.evidence === 'seen').length;
  return (
    <div className="bodies__person" aria-label={`Skeleton of ${person.key}`}>
      <h4>{person.key}</h4>
      <dl className="bodies__facts">
        <dt>Height</dt>
        <dd>
          {fixed(p.stature_m, 2, ' m')} ± {fixed(p.stature_sigma_m, 2, ' m')}
        </dd>
        <dt>Placed</dt>
        <dd>
          ± {fixed(p.depth_sigma_m, 2, ' m')} along the camera ray
          {p.ground_method ? `; feet ${fixed(p.ground_offset_m, 2, ' m')} from the ground position (${p.ground_method})` : ''}
        </dd>
        <dt>Lowest point</dt>
        <dd>{fixed(p.lowest_m, 2, ' m')}</dd>
        <dt>Lean</dt>
        <dd>{fixed(p.lean_deg, 0, '°')}</dd>
        <dt>Off the 2D landmarks</dt>
        <dd>
          {fixed(r.median_px, 1, ' px')} median of {r.count}
        </dd>
        <dt>Frames</dt>
        <dd>
          {person.frames.length} ({seen} of {person.joints.length} joints seen in the incident frame)
        </dd>
        <dt>2D labels</dt>
        <dd>{person.label_swap ?? 'as given'}</dd>
        <dt>Uncertain</dt>
        <dd>{uncertain.length ? uncertain.map((j) => j.name.replace(/_/g, ' ')).join(', ') : 'none'}</dd>
      </dl>
      {person.alternatives.length ? (
        <>
          <h5>Other plausible solutions</h5>
          <ul className="bodies__list">
            {person.alternatives.map((a) => (
              <li key={a.label}>
                {a.label}: energy +{a.energy_delta.toFixed(1)}, {a.moved_joint.replace(/_/g, ' ')} moves{' '}
                {a.moved_m.toFixed(2)} m
              </li>
            ))}
          </ul>
        </>
      ) : null}
      <h5>Energy (weighted)</h5>
      <dl className="bodies__facts">
        {ENERGY_TERMS.map((t) => (
          <div key={t} className="bodies__term">
            <dt>{TERM_LABEL[t]}</dt>
            <dd>{fixed(person.energies[t], 1)}</dd>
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
