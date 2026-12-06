import { useEffect, useMemo, useState } from 'react';
import { PoseOverlay } from '../pose/PoseOverlay';
import { BONES, type PersonLandmarks } from '../pose/pose-api';
import {
  APPROACH_LABEL,
  bodyPeople,
  getBodyModels,
  PLACEMENT_LABEL,
  PROMPT_LABEL,
  type BodyApproach,
  type BodyModelEntry,
  type BodyPeople,
  type BodyRecord,
  type FrameAppearance,
  type PersonBody,
  type PlacementMode,
  type PromptMode,
} from './bodies-api';
import { LEVEL_COLOUR, LEVEL_LABEL, LEVEL_MARK, LEVELS } from './confidence';
import { HybridDetails, HybridOptions, hybridSummary } from './HybridPanel';
import { SkeletonDetails, SkeletonOptions } from './SkeletonPanel';
import { SummaryDetails } from './SummaryPanel';
import { median, skeletonSummary } from './skeleton-summary';
import type { BodiesState } from './use-bodies';

const fixed = (v: number | null | undefined, digits = 2, unit = '') => (v === null || v === undefined ? '—' : `${v.toFixed(digits)}${unit}`);

/**
 * The bodies' keypoints projected into the frame, as their body parts'
 * confidence: grey dots high, amber half-filled medium, red rings low
 * (hidden, outside the frame, or off), on a faint stick figure.
 */
function ConfidenceOverlay({ record, width, height, selectedKey }: {
  readonly record: BodyRecord;
  readonly width: number;
  readonly height: number;
  readonly selectedKey: string | null;
}) {
  const unit = Math.max(width, height) / 1280;
  const index = new Map(record.result.landmarks.map((name, i) => [name, i]));
  return (
    <svg className="pose-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-label="Body part confidence" role="img">
      {bodyPeople(record.result).map((p) => {
        const levels = new Map((p.summary?.landmarks ?? []).map((lm) => [lm.name, lm.level]));
        const at = (name: string) => {
          const i = index.get(name);
          return i === undefined ? null : (p.keypoints_image[i] ?? null);
        };
        const picked = selectedKey === p.key;
        return (
          <g key={p.key} opacity={selectedKey === null || picked ? 1 : 0.5} data-testid="confidence-person">
            {BONES.map(([a, b]) => {
              const pa = at(a);
              const pb = at(b);
              if (pa === null || pb === null) return null;
              return (
                <line key={`${a}-${b}`} x1={pa[0]} y1={pa[1]} x2={pb[0]} y2={pb[1]} stroke="#e2e8f0" strokeOpacity={0.5}
                  strokeWidth={0.6 * unit} />
              );
            })}
            {record.result.landmarks.map((name) => {
              const q = at(name);
              const level = levels.get(name);
              if (q === null || level === undefined) return null;
              const r = (picked ? 1.6 : 1.3) * unit;
              return (
                <g key={name} data-testid={`part-${level}`}>
                  <circle cx={q[0]} cy={q[1]} r={r} fill={level === 'low' ? 'none' : LEVEL_COLOUR[level]}
                    stroke={LEVEL_COLOUR[level]} strokeWidth={(level === 'low' ? 0.8 : 0.3) * unit}
                    fillOpacity={level === 'medium' ? 0.55 : 1} />
                  <title>{`${p.key} ${name.replace(/_/g, ' ')}: ${LEVEL_LABEL[level].toLowerCase()}`}</title>
                </g>
              );
            })}
          </g>
        );
      })}
    </svg>
  );
}

/** The bodies' keypoints projected into the frame, drawn as stick figures (as the 2D landmarks are). */
export function BodyOverlay({ record, width, height, selectedKey, highlight = false }: {
  readonly record: BodyRecord;
  readonly width: number;
  readonly height: number;
  readonly selectedKey: string | null;
  /** Colour each projected part by its confidence instead. */
  readonly highlight?: boolean;
}) {
  const people = useMemo<PersonLandmarks[]>(
    () =>
      bodyPeople(record.result).map((p) => ({
        id: p.key,
        points: p.keypoints_image.map((q) => (q === null ? null : ([q[0], q[1], 1] as const))),
        seen: p.keypoints_image.filter((q) => q !== null).length,
        association: { status: 'clear', on_person: 1, on_others: 0, overlap: 0, span: 1, reference: 'box' },
      })),
    [record],
  );
  if (highlight && bodyPeople(record.result).some((p) => p.summary)) {
    return <ConfidenceOverlay record={record} width={width} height={height} selectedKey={selectedKey} />;
  }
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
  /** Colour the body parts by confidence, in 3D and on the frame. */
  readonly highlight?: boolean;
  readonly onHighlight?: (highlight: boolean) => void;
  /** The reconstruction style shown (each is saved apart). */
  readonly approach?: BodyApproach;
  readonly onApproach?: (approach: BodyApproach) => void;
}

/** The body models that can be chosen (approaches A and C), once listed. */
function useBodyModels(): BodyModelEntry[] | null {
  const [models, setModels] = useState<BodyModelEntry[] | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    getBodyModels(controller.signal).then(setModels, () => undefined);
    return () => controller.abort();
  }, []);
  return models;
}

/**
 * 3D bodies: choose the reconstruction style, run it, and see how well each
 * body agrees with the frame. A (appearance first): SAM 3D Body, prompted
 * and placed. B (geometry first): a skeleton fitted to the camera, the
 * pitch and human proportions, with its uncertainty. C (hybrid): A's body,
 * fitted to the geometry.
 */
export function BodyPanel(props: BodyPanelProps) {
  const { approach = 'appearance', onApproach } = props;
  return (
    <section className="selection__section bodies" aria-label="3D bodies">
      <h3>3D bodies</h3>
      {onApproach ? (
        <div className="bodies__options">
          <label>
            Style{' '}
            <select value={approach} onChange={(e) => onApproach(e.target.value as BodyApproach)} aria-label="Reconstruction style">
              {(Object.keys(APPROACH_LABEL) as BodyApproach[]).map((a) => (
                <option key={a} value={a}>
                  {APPROACH_LABEL[a]}
                </option>
              ))}
            </select>
          </label>
        </div>
      ) : null}
      {approach === 'geometric' ? (
        <GeometricSection {...props} />
      ) : approach === 'hybrid' ? (
        <HybridSection {...props} />
      ) : (
        <AppearanceSection {...props} />
      )}
    </section>
  );
}

/** Approach B: fit, summary, the selected person's skeleton. */
function GeometricSection(props: BodyPanelProps) {
  const { state, selectedKey } = props;
  const [people, setPeople] = useState<BodyPeople>('all');
  const status = state.status;
  const record = status?.record ?? null;
  const result = record !== null && record.result.approach === 'geometric' ? record.result : null;
  const person = result?.people.find((p) => p.key === selectedKey) ?? null;
  return (
    <>
      <p className="selection__note">
        Each person’s 2D landmarks fitted as a 3D skeleton to the calibrated camera, the pitch and approximate human
        proportions, over neighbouring frames. Joints land where the geometry puts them; the mannequin is thin where a
        joint was not seen or another 3D solution fits nearly as well.
      </p>
      {state.error ? (
        <p className="frame-tool__error" role="alert">
          {state.error}
        </p>
      ) : null}
      <SkeletonOptions
        busy={state.busy}
        people={people}
        onPeople={setPeople}
        onReconstruct={(options) => void state.reconstruct(options)}
        again={result !== null}
      />
      {status !== null && result !== null ? (
        <>
          <p className={status.state === 'stale' ? 'detection__warning' : 'selection__note'} role="note">
            {status.state === 'stale' ? `Out of date: ${status.reason} ` : ''}
            {skeletonSummary(result)}
            {result.skipped.length ? ` Skipped: ${result.skipped.map((s) => `${s.key} (${s.reason})`).join(', ')}.` : ''}
          </p>
          <ShowToggles {...props} />
          {person !== null ? (
            <>
              <SummaryDetails summary={person.summary} />
              <SkeletonDetails person={person} />
            </>
          ) : (
            <p className="selection__note">Select a person to see their skeleton’s placement, uncertainty and checks.</p>
          )}
        </>
      ) : status?.state === 'none' ? (
        <p className="selection__note">Not fitted yet.</p>
      ) : null}
    </>
  );
}

/** Approach C: A's body, fitted; the start beside the fit. */
function HybridSection(props: BodyPanelProps) {
  const { state, selectedKey } = props;
  const models = useBodyModels();
  const status = state.status;
  const record = status?.record ?? null;
  const result = record !== null && record.result.approach === 'hybrid' ? record.result : null;
  const person = result?.people.find((p) => p.key === selectedKey) ?? null;
  return (
    <>
      <p className="selection__note">
        Approach A’s realistic body (SAM 3D Body), then fitted: moved, scaled, turned and slightly re-posed to meet the 2D
        landmarks through the calibrated camera, the pitch, the ground position, a height prior and an upright trunk. Its
        shape and proportions stay the model’s.
      </p>
      {state.error ? (
        <p className="frame-tool__error" role="alert">
          {state.error}
        </p>
      ) : null}
      <HybridOptions
        busy={state.busy}
        models={models}
        again={result !== null}
        onReconstruct={(options) => void state.reconstruct(options)}
      />
      {status !== null && result !== null ? (
        <>
          <p className={status.state === 'stale' ? 'detection__warning' : 'selection__note'} role="note">
            {status.state === 'stale' ? `Out of date: ${status.reason} ` : ''}
            {hybridSummary(result)}
            {result.skipped.length ? ` Skipped: ${result.skipped.map((s) => `${s.key} (${s.reason})`).join(', ')}.` : ''}
          </p>
          <ShowToggles {...props} />
          {person !== null ? (
            <>
              <SummaryDetails summary={person.summary} />
              <HybridDetails person={person} />
            </>
          ) : (
            <p className="selection__note">Select a person to see their body’s start, fit and corrections.</p>
          )}
        </>
      ) : status?.state === 'none' ? (
        <p className="selection__note">Not fitted yet.</p>
      ) : null}
    </>
  );
}

function ShowToggles({
  showBodies,
  onShowBodies,
  showOverlay,
  onShowOverlay,
  highlight = false,
  onHighlight,
}: Pick<BodyPanelProps, 'showBodies' | 'onShowBodies' | 'showOverlay' | 'onShowOverlay' | 'highlight' | 'onHighlight'>) {
  return (
    <>
      <div className="selection__actions">
        <label>
          <input type="checkbox" checked={showBodies} onChange={(e) => onShowBodies(e.target.checked)} /> Bodies in 3D
        </label>
        <label>
          <input type="checkbox" checked={showOverlay} onChange={(e) => onShowOverlay(e.target.checked)} /> Projected on
          the frame
        </label>
        {onHighlight ? (
          <label>
            <input type="checkbox" checked={highlight} onChange={(e) => onHighlight(e.target.checked)} /> Highlight
            uncertain body parts
          </label>
        ) : null}
      </div>
      {highlight ? (
        <ul className="bodies__key" aria-label="Confidence colours">
          {LEVELS.map((l) => (
            <li key={l}>
              <span className="bodies__swatch" style={{ background: LEVEL_COLOUR[l] }} aria-hidden="true" />
              {LEVEL_MARK[l]} {LEVEL_LABEL[l]}
            </li>
          ))}
        </ul>
      ) : null}
    </>
  );
}

/** Approach A: SAM 3D Body, its prompts and placement. */
function AppearanceSection(props: BodyPanelProps) {
  const { state, selectedKey } = props;
  const models = useBodyModels();
  const [picked, setModel] = useState<string>('');
  const [prompts, setPrompts] = useState<PromptMode>('worst');
  const [placement, setPlacement] = useState<PlacementMode>('contact');
  const [people, setPeople] = useState<BodyPeople>('all');
  const [mask, setMask] = useState(true);
  const model = picked || (models?.find((x) => x.default)?.name ?? '');

  const status = state.status;
  const record: (BodyRecord & { readonly result: FrameAppearance }) | null =
    status?.record && status.record.result.approach === 'appearance'
      ? (status.record as BodyRecord & { readonly result: FrameAppearance })
      : null;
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
    <>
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
          <ShowToggles {...props} />
          {person !== null ? (
            <>
              <SummaryDetails summary={person.summary} />
              <PersonDetails person={person} />
            </>
          ) : (
            <p className="selection__note">Select a person to see their body’s placement and checks.</p>
          )}
        </>
      ) : status?.state === 'none' ? (
        <p className="selection__note">Not reconstructed yet.</p>
      ) : null}
    </>
  );
}
