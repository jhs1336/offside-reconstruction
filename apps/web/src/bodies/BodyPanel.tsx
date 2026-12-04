import { useEffect, useMemo, useState } from 'react';
import { PoseOverlay } from '../pose/PoseOverlay';
import type { PersonLandmarks } from '../pose/pose-api';
import {
  getBodyModels,
  PLACEMENT_LABEL,
  PROMPT_LABEL,
  type BodyModelEntry,
  type BodyPeople,
  type BodyRecord,
  type PersonBody,
  type PlacementMode,
  type PromptMode,
} from './bodies-api';
import type { BodiesState } from './use-bodies';

const median = (values: readonly number[]): number | null => {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

const fixed = (v: number | null | undefined, digits = 2, unit = '') => (v === null || v === undefined ? '—' : `${v.toFixed(digits)}${unit}`);

/** The bodies' keypoints projected into the frame, drawn as stick figures (as the 2D landmarks are). */
export function BodyOverlay({ record, width, height, selectedKey }: {
  readonly record: BodyRecord;
  readonly width: number;
  readonly height: number;
  readonly selectedKey: string | null;
}) {
  const people = useMemo<PersonLandmarks[]>(
    () =>
      record.result.people.map((p) => ({
        id: p.key,
        points: p.keypoints_image.map((q) => (q === null ? null : ([q[0], q[1], 1] as const))),
        seen: p.keypoints_image.filter((q) => q !== null).length,
        association: { status: 'clear', on_person: 1, on_others: 0, overlap: 0, span: 1, reference: 'box' },
      })),
    [record],
  );
  return (
    <PoseOverlay
      width={width}
      height={height}
      landmarks={record.result.landmarks}
      people={people}
      threshold={0.5}
      selected={selectedKey}
    />
  );
}

function PersonDetails({ person }: { readonly person: PersonBody }) {
  const p = person.placement;
  const r = person.reprojection;
  return (
    <div className="bodies__person" aria-label={`Body of ${person.key}`}>
      <h4>{person.key}</h4>
      <dl className="bodies__facts">
        <dt>Placed</dt>
        <dd>
          {p.mode === 'contact' ? 'feet on the pitch' : 'at the ground position'}
          {p.ground_method ? ` (ground position from ${p.ground_method})` : ''}
        </dd>
        <dt>Height</dt>
        <dd>
          {fixed(p.stature_m, 2, ' m')} (model’s own {fixed(p.model_stature_m, 2, ' m')})
        </dd>
        <dt>Model’s depth</dt>
        <dd>
          {p.contact_scale === null ? '—' : `${((p.contact_scale - 1) * 100).toFixed(0)}% off the image-consistent one`}
        </dd>
        <dt>From ground position</dt>
        <dd>{fixed(p.ground_offset_m, 2, ' m')}</dd>
        <dt>Lowest point</dt>
        <dd>{fixed(p.lowest_m, 2, ' m')}</dd>
        <dt>Lean</dt>
        <dd>{fixed(p.lean_deg, 0, '°')}</dd>
        <dt>Off the 2D landmarks</dt>
        <dd>
          {fixed(r.median_px, 1, ' px')} median of {r.count}
          {r.unclicked_count < r.count ? `; ${fixed(r.unclicked_median_px, 1, ' px')} of the ${r.unclicked_count} not clicked` : ''}
        </dd>
        <dt>Silhouette vs mask</dt>
        <dd>{person.silhouette_iou === null ? 'no mask' : `IoU ${person.silhouette_iou.toFixed(2)}`}</dd>
        <dt>Clicks</dt>
        <dd>{person.clicks.length ? person.clicks.join(', ') : (person.prompt_note ?? 'none')}</dd>
      </dl>
      {person.notes.map((n) => (
        <p key={n} className="detection__warning" role="note">
          {n}
        </p>
      ))}
    </div>
  );
}

interface BodyPanelProps {
  readonly state: BodiesState;
  readonly selectedKey: string | null;
  readonly showBodies: boolean;
  readonly onShowBodies: (show: boolean) => void;
  readonly showOverlay: boolean;
  readonly onShowOverlay: (show: boolean) => void;
}

/**
 * 3D bodies, approach A (appearance first): reconstruct the people with
 * SAM 3D Body, choose how it is prompted and placed, and see how well each
 * body agrees with the frame.
 */
export function BodyPanel({ state, selectedKey, showBodies, onShowBodies, showOverlay, onShowOverlay }: BodyPanelProps) {
  const [models, setModels] = useState<BodyModelEntry[] | null>(null);
  const [model, setModel] = useState<string>('');
  const [prompts, setPrompts] = useState<PromptMode>('worst');
  const [placement, setPlacement] = useState<PlacementMode>('contact');
  const [people, setPeople] = useState<BodyPeople>('all');
  const [mask, setMask] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    getBodyModels(controller.signal).then(
      (list) => {
        setModels(list);
        setModel((m) => m || (list.find((x) => x.default)?.name ?? ''));
      },
      () => undefined,
    );
    return () => controller.abort();
  }, []);

  const status = state.status;
  const record = status?.record ?? null;
  const chosen = models?.find((m) => m.name === model) ?? null;
  const summary = useMemo(() => {
    if (record === null) return null;
    const ps = record.result.people;
    return {
      px: median(ps.flatMap((p) => (p.reprojection.median_px === null ? [] : [p.reprojection.median_px]))),
      iou: median(ps.flatMap((p) => (p.silhouette_iou === null ? [] : [p.silhouette_iou]))),
      fallbacks: ps.filter((p) => p.placement.mode !== record.result.placement).length,
    };
  }, [record]);
  const person = record?.result.people.find((p) => p.key === selectedKey) ?? null;

  return (
    <section className="selection__section bodies" aria-label="3D bodies">
      <h3>3D bodies (A: appearance first)</h3>
      <p className="selection__note">
        A realistic body for each person (SAM 3D Body), prompted with their 2D landmarks and mask, then put on the pitch
        through the calibration. Where the frame hides a limb, the model guesses it.
      </p>
      {state.error ? (
        <p className="frame-tool__error" role="alert">
          {state.error}
        </p>
      ) : null}
      {chosen !== null && !chosen.available ? (
        <p className="detection__warning" role="note">
          {chosen.reason}
        </p>
      ) : null}
      {chosen !== null && chosen.available && !chosen.installed ? (
        <p className="selection__note">
          {chosen.weights} is downloaded on the first run (about 3 GB). It is gated on Hugging Face: request access to
          it with your account and log in on this machine (hf auth login) first.
        </p>
      ) : null}
      <div className="bodies__options">
        <label>
          Model{' '}
          <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Body model">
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
          Placement{' '}
          <select value={placement} onChange={(e) => setPlacement(e.target.value as PlacementMode)} aria-label="Placement">
            {(Object.keys(PLACEMENT_LABEL) as PlacementMode[]).map((k) => (
              <option key={k} value={k}>
                {PLACEMENT_LABEL[k]}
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
          <input type="checkbox" checked={mask} onChange={(e) => setMask(e.target.checked)} /> Give the person’s mask
        </label>
      </div>
      <div className="selection__actions">
        <button
          type="button"
          disabled={state.busy || (chosen !== null && !chosen.available)}
          onClick={() => void state.reconstruct({ model: model || undefined, prompts, placement, people, mask })}
        >
          {record === null ? 'Reconstruct the bodies' : 'Reconstruct again'}
        </button>
        {state.busy ? <span role="status">Reconstructing…</span> : null}
      </div>
      {status !== null && record !== null && summary !== null ? (
        <>
          <p className={status.state === 'stale' ? 'detection__warning' : 'selection__note'} role="note">
            {status.state === 'stale' ? `Out of date: ${status.reason} ` : ''}
            {record.result.people.length} bod{record.result.people.length === 1 ? 'y' : 'ies'} by {record.result.model.name} on{' '}
            {record.result.model.device} in {record.result.elapsed_s.toFixed(1)} s; clicks{' '}
            {PROMPT_LABEL[record.result.prompts.mode].toLowerCase()}
            {record.result.prompts.landmark_model ? ` from ${record.result.prompts.landmark_model}` : ' (no 2D landmarks)'}.
            Median {fixed(summary.px, 1, ' px')} off the 2D landmarks, silhouette IoU {fixed(summary.iou, 2)}
            {summary.fallbacks ? `; ${summary.fallbacks} placed the other way (see each person)` : ''}.
            {record.result.skipped.length ? ` Skipped: ${record.result.skipped.map((s) => `${s.key} (${s.reason})`).join(', ')}.` : ''}
          </p>
          <div className="selection__actions">
            <label>
              <input type="checkbox" checked={showBodies} onChange={(e) => onShowBodies(e.target.checked)} /> Bodies in 3D
            </label>
            <label>
              <input type="checkbox" checked={showOverlay} onChange={(e) => onShowOverlay(e.target.checked)} /> Projected
              on the frame
            </label>
          </div>
          {person !== null ? (
            <PersonDetails person={person} />
          ) : (
            <p className="selection__note">Select a person to see their body’s placement and checks.</p>
          )}
        </>
      ) : status?.state === 'none' ? (
        <p className="selection__note">Not reconstructed yet.</p>
      ) : null}
    </section>
  );
}
