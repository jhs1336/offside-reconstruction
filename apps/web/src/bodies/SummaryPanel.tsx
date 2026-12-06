import { useState } from 'react';
import type { ConfidenceLevel, PersonSummary, QualityComponent } from './bodies-api';
import {
  byConfidence,
  COMPONENT_LABEL,
  facingWords,
  LEVEL_COLOUR,
  LEVEL_LABEL,
  LEVEL_MARK,
  LEVELS,
  partName,
  partReason,
  VISIBILITY_LABEL,
} from './confidence';
import { fixed } from './skeleton-summary';

const pct = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${Math.round(v * 100)}%`);

function Meter({ value, label }: { readonly value: number; readonly label: string }) {
  return (
    <span className="bodies__meter" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={value} aria-label={label}>
      <span style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
    </span>
  );
}

/**
 * What every approach's person carries: how it was made, where it stands,
 * its size and turn, its quality score and each body part's confidence
 * (the least sure first; the high ones folded away).
 */
export function SummaryDetails({ summary }: { readonly summary: PersonSummary | null | undefined }) {
  const [showHigh, setShowHigh] = useState(false);
  if (!summary) {
    return (
      <p className="selection__note" role="note">
        This reconstruction was made before body part confidence was recorded: reconstruct again to see it.
      </p>
    );
  }
  const { method, ground, scale, orientation, quality } = summary;
  const parts = byConfidence(summary.landmarks);
  const counts = Object.fromEntries(LEVELS.map((l) => [l, parts.filter((p) => p.level === l).length])) as Record<
    ConfidenceLevel,
    number
  >;
  const shown = showHigh ? parts : parts.filter((p) => p.level !== 'high');
  const components = Object.entries(quality.components) as [QualityComponent, number][];
  return (
    <div className="bodies__summary" aria-label="Reconstruction summary">
      <h5>
        Quality {quality.score.toFixed(2)} ({quality.grade})
      </h5>
      <Meter value={quality.score} label="Quality score" />
      <dl className="bodies__facts bodies__components">
        {components.map(([k, v]) => (
          <div key={k} className="bodies__term">
            <dt>
              {COMPONENT_LABEL[k]}
              {quality.weakest === k ? ' (weakest)' : ''}
            </dt>
            <dd>
              <Meter value={v} label={COMPONENT_LABEL[k]} /> {v.toFixed(2)}
            </dd>
          </div>
        ))}
      </dl>
      <dl className="bodies__facts">
        <dt>Method</dt>
        <dd>
          {method.label}
          {method.landmark_model ? `; 2D landmarks ${method.landmark_model}` : ''}
          {method.details.length ? ` (${method.details.join('; ')})` : ''}
        </dd>
        <dt>Ground position</dt>
        <dd>
          x {ground.support_pitch_m[0].toFixed(2)}, z {ground.support_pitch_m[1].toFixed(2)} m
          {ground.offset_m !== null
            ? `; ${ground.offset_m.toFixed(2)} m from the ground position${ground.method ? ` (${ground.method})` : ''}`
            : ''}
          {ground.sigma_m !== null ? ` (± ${ground.sigma_m.toFixed(2)} m)` : ''}
        </dd>
        <dt>Scale</dt>
        <dd>
          {fixed(scale.stature_m, 2, ' m')} tall
          {scale.stature_sigma_m !== null ? ` ± ${scale.stature_sigma_m.toFixed(2)}` : ''}
          {scale.scale !== null ? `; ×${scale.scale.toFixed(2)} of the body model’s ${fixed(scale.model_stature_m, 2, ' m')}` : ''}
        </dd>
        <dt>Orientation</dt>
        <dd>
          facing {facingWords(orientation.facing_deg)}; trunk lean {fixed(orientation.trunk_lean_deg, 0, '°')}
          {orientation.confidence !== null ? ` (hips and shoulders ${pct(orientation.confidence)} sure)` : ''}
        </dd>
        <dt>Offside parts</dt>
        <dd>{pct(summary.offside_confidence)} mean confidence (arms left out)</dd>
      </dl>
      <h5>Body parts</h5>
      <p className="selection__note">
        {LEVELS.map((l) => `${counts[l]} ${LEVEL_LABEL[l].toLowerCase().replace(' confidence', '')}`).join(', ')}.
      </p>
      {shown.length ? (
        <ul className="bodies__parts" aria-label="Body part confidence">
          {shown.map((p) => (
            <li key={p.name} data-level={p.level}>
              <span className="bodies__level" style={{ color: LEVEL_COLOUR[p.level] }} aria-hidden="true">
                {LEVEL_MARK[p.level]}
              </span>
              <span className="bodies__part-name">{partName(p.name)}</span>{' '}
              <span className="bodies__part-value">
                {LEVEL_LABEL[p.level].replace(' confidence', '')} {p.confidence.toFixed(2)}
              </span>{' '}
              <span className="bodies__part-reason">
                {partReason(p)}
                {p.visibility !== 'visible' && !/^(behind|hidden|outside)/.test(partReason(p))
                  ? ` (${VISIBILITY_LABEL[p.visibility]})`
                  : ''}
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="selection__note">Every body part is high confidence.</p>
      )}
      {counts.high > 0 ? (
        <button type="button" className="bodies__more" onClick={() => setShowHigh((v) => !v)}>
          {showHigh ? 'Hide the high-confidence parts' : `Show the ${counts.high} high-confidence parts`}
        </button>
      ) : null}
    </div>
  );
}
