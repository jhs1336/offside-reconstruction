/** The Bodies step, measured: every setting of the three methods, how each body came out, and what was changed to get there. */
import { useState } from 'react';
import {
  bodyPeople, ENERGY_TERMS, getBodies, getBodyModels, HYBRID_TERMS, PLACEMENT_LABEL, PROMPT_LABEL, reconstructBodies,
  type BodyApproach, type BodyPeople, type FrameBodies, type PersonBody, type PersonHybrid, type PersonSkeleton, type PersonSummary, type QualityComponent, type ReconstructOptions,
} from '../../../bodies/bodies-api';
import { byConfidence, COMPONENT_LABEL, facingWords, partReason, VISIBILITY_LABEL } from '../../../bodies/confidence';
import { setMeasuredBodies } from '../../../offside/offside-api';
import type { PersonReprojection } from '../../../world/world-api';
import { GROUP_LABEL, shiftWords } from '../../../world/reprojection';
import { APPROACHES } from '../../incident/use-incident';
import { Button, Check, Facts, NumberField, Section, Segments, Setting } from '../../ui/controls';
import { LEVEL } from '../colours';
import { at, change, m, median, num, pct, px, when, words, within } from '../format';
import type { StepProps } from '../IncidentTools';
import { Column, Columns, Notes, Problem, Raw, Table } from '../ui';
import { useAct, useRead } from '../use-read';

const NAME: Readonly<Record<BodyApproach, string>> = { hybrid: 'Hybrid', appearance: 'Appearance', geometric: 'Geometric' };
const TERM: Readonly<Record<string, string>> = { reprojection: 'Landmarks in the frame', ground: 'Feet on the ground', stature: 'Usual height', upright: 'Upright trunk', pose: 'Usual pose', bone: 'Bone lengths', temporal: 'Smooth over time' };
const ANY = [['all', 'Everyone'], ['roles', 'Only those involved']] as const;

/** Every setting there is; the app itself uses the measured defaults. */
function Make({ work, approach, onMade }: StepProps & { readonly approach: BodyApproach; readonly onMade: () => void }) {
  const models = useRead('body models', getBodyModels);
  const [model, setModel] = useState('');
  const [prompts, setPrompts] = useState('worst');
  const [placement, setPlacement] = useState('contact');
  const [people, setPeople] = useState<string>('all');
  const [offsets, setOffsets] = useState('measured');
  const [proportions, setProportions] = useState('measured');
  const [frames, setFrames] = useState<Readonly<Record<string, number>>>({ hybrid: 0, geometric: 3 });
  const [mask, setMask] = useState(true);
  const [hypotheses, setHypotheses] = useState(true);
  const [weights, setWeights] = useState<Readonly<Record<string, number>>>({});
  const { busy, error, act } = useAct();
  const terms: readonly string[] = approach === 'hybrid' ? HYBRID_TERMS : approach === 'geometric' ? ENERGY_TERMS : [];
  const meshes = approach !== 'geometric';
  const mine = (models.data ?? []).filter((x) => x.approach === 'appearance' || x.approach === approach);
  const entry = mine.find((x) => (model === '' ? x.default : x.name === model));
  const start = () => void act('bodies', async () => {
    const options = {
      people: people as BodyPeople, ...Object.fromEntries(terms.map((t) => [`w_${t}`, weights[t] ?? 1])),
      ...(meshes ? { model: model || undefined, prompts, mask } : { window: frames.geometric, hypotheses, proportions }),
      ...(approach === 'appearance' ? { placement } : null), ...(approach === 'hybrid' ? { offsets, frames: frames.hybrid } : null),
    } as ReconstructOptions;
    await reconstructBodies(work.id, approach, options);
    await setMeasuredBodies(work.id, approach);
    // As the app does after its own: the bodies, then everything measured on them.
    await work.loadBodies();
    await work.people.reload();
    onMade();
  });
  return (
    <Section title={`Make them, ${NAME[approach].toLowerCase()}`}>
      <Setting label="People" value={people} options={ANY} onChange={setPeople} />
      {meshes ? (
        <>
          <Setting label="Body model" value={model} options={mine.map((x) => [x.default ? '' : x.name, `${x.name}${x.installed ? '' : ' (not downloaded)'}`] as const)} onChange={setModel} />
          <Setting label="Landmarks given to it" value={prompts} options={Object.entries(PROMPT_LABEL)} onChange={setPrompts} />
        </>
      ) : <Setting label="Bone proportions" value={proportions} options={[['measured', 'Measured'], ['template', 'Usual ones']]} onChange={setProportions} />}
      {approach === 'appearance' ? <Setting label="Placed" value={placement} options={Object.entries(PLACEMENT_LABEL)} onChange={setPlacement} /> : null}
      {approach === 'hybrid' ? <Setting label="Landmarks meant" value={offsets} options={[['measured', 'As the body model has them'], ['none', 'As they were found']]} onChange={setOffsets} /> : null}
      {approach !== 'appearance' ? <div className="setting"><span>Frames either side</span><NumberField label="Frames either side" unit="" digits={0} max={12} value={frames[approach]} onSet={(v) => setFrames({ ...frames, [approach]: Math.round(v ?? 0) })} /></div> : null}
      {meshes ? <Check label="Give it their masks" on={mask} onChange={setMask} /> : <Check label="Look for other solutions" on={hypotheses} onChange={setHypotheses} />}
      {terms.length > 0 ? <h3>What counts, and how much</h3> : null}
      {terms.map((t) => <div key={t} className="setting"><span>{TERM[t]}</span><NumberField label={`Weight: ${TERM[t]}`} unit="" digits={1} max={100} value={weights[t] ?? 1} onSet={(v) => setWeights({ ...weights, [t]: v ?? 1 })} /></div>)}
      {entry && !entry.available ? <Problem text={entry.reason} /> : null}
      <Problem text={error ?? models.error} />
      <div className="actions"><Button disabled={busy !== null || work.building || work.queued || work.job !== null || entry?.available === false} onClick={start}>{busy !== null ? 'Making them' : 'Make these bodies'}</Button></div>
      <p className="note">The offside line is then measured on these.</p>
    </Section>
  );
}

function Whole({ result }: { readonly result: FrameBodies }) {
  const ps = bodyPeople(result);
  const rows: (readonly [string, string])[] = [['Bodies', String(ps.length)], ['Took', `${result.elapsed_s.toFixed(1)} s`], ['Made', when(result.created_at)]];
  if (result.approach !== 'hybrid') rows.push(['Off the landmarks', px(median(ps.map((p) => p.reprojection.median_px)))]);
  if (result.approach === 'geometric') rows.push(['Landmarks', result.landmark_model ?? 'none'], ['Frames either side', result.window.used ? String(result.window.window) : `none: ${result.window.reason ?? ''}`], ['Bones', result.settings.proportions_model ? `measured for ${result.settings.proportions_model}` : 'usual ones'], ['With another solution', String(result.people.filter((p) => p.alternatives.length > 0).length)]);
  else {
    rows.push(['Model', `${result.model.name} on ${result.model.device}`], ['Landmarks', result.prompts.landmark_model ?? 'none'], ['Given', PROMPT_LABEL[result.prompts.mode]]);
    if (result.approach === 'hybrid') {
      const s = result.sequence;
      rows.push(
        ['Fitted in', `${result.fit_elapsed_s.toFixed(1)} s, ${result.evaluations.toLocaleString()} tries`],
        ['Off the landmarks', change(median(result.people.map((p) => p.start.reprojection_median_px)), median(result.people.map((p) => p.reprojection.median_px)), 1, ' px')],
        ['Off the feet', change(median(result.people.map((p) => p.start.ground_offset_m)), median(result.people.map((p) => p.placement.ground_offset_m)), 2, ' m')],
        ['Over their mask', change(median(result.people.map((p) => p.start.silhouette_iou)), median(result.people.map((p) => p.silhouette_iou)))],
        ['Offsets', result.settings.offsets_model ? `measured for ${result.settings.offsets_model}` : 'none'],
        ['Frames around', s?.used ? `±${s.frames}, ${s.bodies} more bodies` : `none${s?.reason ? `: ${s.reason}` : ''}`],
      );
    }
  }
  return (
    <>
      <Facts rows={rows} />
      {result.skipped.length > 0 ? <p className="note">Left out: {result.skipped.map((s) => `${s.key} (${s.reason})`).join(', ')}</p> : null}
    </>
  );
}

function Summary({ of: s }: { readonly of: PersonSummary }) {
  return (
    <>
      <Section title={`Quality ${s.quality.score.toFixed(2)}, ${s.quality.grade}`}>
        <Facts rows={(Object.entries(s.quality.components) as [QualityComponent, number][]).map(([k, v]) => [`${COMPONENT_LABEL[k]}${k === s.quality.weakest ? ', weakest' : ''}`, <span key={k}><span className="dev-meter"><i style={{ width: `${v * 100}%` }} /></span>{v.toFixed(2)}</span>] as const)} />
        <Facts rows={[
          ['Stands at', at(s.ground.support_pitch_m, 2)], ['From where the feet were found', `${m(s.ground.offset_m)}${s.ground.method ? `, by ${s.ground.method}` : ''}`], ['Placed to within', m(s.ground.sigma_m)], ['Lowest point', m(s.ground.lowest_m)],
          ['Height', `${m(s.scale.stature_m)}${within(s.scale.stature_sigma_m)}`], ['Of the model’s own', s.scale.scale === null ? '–' : `×${s.scale.scale.toFixed(3)} of ${m(s.scale.model_stature_m)}`],
          ['Facing', facingWords(s.orientation.facing_deg)], ['Trunk leans', num(s.orientation.trunk_lean_deg, 0, '°')], ['Sure of the parts that count', pct(s.offside_confidence)],
        ]} />
      </Section>
      <Section title="How sure each part is">
        <Table label="How sure each part is" rows={byConfidence(s.landmarks)} keyOf={(l) => l.name} columns={[
          { head: 'Part', cell: (l) => <><i className="dev-swatch" style={{ background: LEVEL[l.level] }} />{words(l.name)}</> },
          { head: 'Sure', right: true, cell: (l) => l.confidence.toFixed(2) },
          { head: 'Landmark', right: true, cell: (l) => l.detector.toFixed(2), tip: 'How sure the 2D model was' },
          { head: 'Off', right: true, cell: (l) => pct(l.error_fraction), tip: 'Of their height in the frame' },
          { head: 'Why', long: true, cell: (l) => `${VISIBILITY_LABEL[l.visibility]}${l.occluder ? ` (${words(l.occluder)})` : ''}. ${partReason(l)}` },
        ]} />
      </Section>
    </>
  );
}

function Fitted({ of: p }: { readonly of: PersonHybrid }) {
  const { start: s, placement: f, correction: c, sequence: q, hidden: h } = p;
  const rows: readonly (readonly [string, string, string])[] = [
    ['Height', m(s.stature_m), `${m(f.stature_m)}${within(f.stature_sigma_m)}`], ['From the feet', m(s.ground_offset_m), m(f.ground_offset_m)], ['Lowest point', m(s.lowest_m), m(f.lowest_m)], ['Trunk leans', num(s.trunk_lean_deg, 0, '°'), num(f.trunk_lean_deg, 0, '°')],
    ['Off the landmarks', px(s.reprojection_median_px), px(p.reprojection.median_px)], ['Over the mask', num(s.silhouette_iou), num(p.silhouette_iou)],
    ...HYBRID_TERMS.map((t) => [TERM[t], num(s.energies[t], 1), num(p.energies[t], 1)] as const), ['All of it', num(s.energy, 1), num(p.energy, 1)],
  ];
  return (
    <Section title="Before and after the fit">
      <Table label="Before and after the fit" rows={rows} keyOf={(r) => r[0]} columns={[{ head: '', cell: (r) => r[0] }, { head: 'Before', right: true, cell: (r) => r[1] }, { head: 'After', right: true, cell: (r) => r[2] }]} />
      <h3>What it changed</h3>
      <Facts rows={[
        ['Moved', `${m(c.moved_m)}, ${m(c.along_ray_m)} of it away from the camera`], ['Size', `×${c.scale.toFixed(3)}`], ['Turned', `${c.rotation_deg.toFixed(0)}°, facing ${c.facing_deg.toFixed(0)}°, leaning ${c.tilt_deg.toFixed(0)}°`], ['Pose', `${m(c.pose_median_m)}, most the ${words(c.pose_max_landmark)} by ${m(c.pose_max_m)}`], ['Joints', `${c.pose_rms_deg.toFixed(1)}° RMS, ${c.pose_max_deg.toFixed(0)}° at most`],
        ['Along the ray', `±${m(f.depth_sigma_m)}`], ['On the pitch', `±${m(f.position_sigma_m)}`], ['Landmarks given', p.clicks.map(words).join(', ') || (p.prompt_note ?? 'none')],
        h ? ['Partly hidden', h.frames.length === 0 ? 'no clear frames to go by' : `${m(h.stature_m)}${within(h.stature_sigma_m)} by ${h.frames.length} clear frames`] : null,
        q ? ['Frames', `${q.frames.length}, one height of ${m(q.stature_m)} where each alone gave ${m(q.per_frame_stature_m)}${within(q.per_frame_stature_sd_m)}`] : null, q ? ['Jitter of the pose', change(q.pose_accel_start, q.pose_accel, 0, ' m/s²')] : null, q ? ['Jitter of the body', change(q.root_accel_start, q.root_accel, 0, ' m/s²')] : null,
      ]} />
    </Section>
  );
}
function Skeleton({ of: p }: { readonly of: PersonSkeleton }) {
  return (
    <Section title="The skeleton’s fit">
      <Facts rows={[
        ['Height', `${m(p.placement.stature_m)}${within(p.placement.stature_sigma_m)}`], ['Along the ray', `±${m(p.placement.depth_sigma_m)}`], ['Leans', num(p.placement.lean_deg, 0, '°')], ['Frames', p.frames.length], ['Left and right', p.label_swap ?? 'as found'], ['Joints seen', `${p.joints.filter((j) => j.evidence === 'seen').length} of ${p.joints.length}`],
        ...ENERGY_TERMS.map((t) => [TERM[t], num(p.energies[t], 1)] as const),
      ]} />
      {p.alternatives.length > 0 ? <><h3>Other solutions nearly as good</h3><Facts rows={p.alternatives.map((a) => [a.label, `+${a.energy_delta.toFixed(1)}, ${words(a.moved_joint)} moves ${m(a.moved_m)}`] as const)} /></> : null}
    </Section>
  );
}
function Placed({ of: p }: { readonly of: PersonBody }) {
  return (
    <Section title="How it was placed">
      <Facts rows={[['Placed', PLACEMENT_LABEL[p.placement.mode]], ['Model’s own depth', p.placement.contact_scale === null ? '–' : `${pct(p.placement.contact_scale - 1)} off`], ['Leans', num(p.placement.lean_deg, 0, '°')], ['Over the mask', num(p.silhouette_iou)], ['Off landmarks not given', `${px(p.reprojection.unclicked_median_px)} over ${p.reprojection.unclicked_count}`], ['Landmarks given', p.clicks.map(words).join(', ') || (p.prompt_note ?? 'none')]]} />
    </Section>
  );
}

function Redrawn({ of: r }: { readonly of: PersonReprojection }) {
  const { fit, box, labels } = r;
  return (
    <Section title="Drawn back into the frame" aside={<span className="note">{r.verdict}</span>}>
      <Facts rows={[
        ['Off by', `${px(r.median_px)}, ${pct(r.median_fraction, 1)} of their size`], ['Far off', `${pct(r.far_share)} of ${r.count} joints`],
        fit ? ['Shifted', `${shiftWords(fit.offset_px)}`] : null, fit ? ['Size', `×${fit.scale.toFixed(3)}`] : null, fit ? ['Pose left over', px(fit.residual_px)] : null,
        box ? ['Against their box', `top ${box.top_px.toFixed(0)}, bottom ${box.bottom_px.toFixed(0)}, left ${box.left_px.toFixed(0)}, right ${box.right_px.toFixed(0)} px`] : null, ['Over the mask', num(r.silhouette_iou)],
        ['When it was fitted', px(r.fit_median_px)], ['Moved since', m(r.scene_shift_m)], r.swapped_median_px !== null ? ['Left and right exchanged', px(r.swapped_median_px)] : null,
        labels ? ['Against hand labels', `${px(labels.median_px)} over ${labels.count}; the 2D landmarks ${px(labels.landmarks_median_px)}`] : null,
      ]} />
      <Table label="By part of the body" rows={r.groups} keyOf={(g) => g.group} columns={[{ head: 'Part', cell: (g) => GROUP_LABEL[g.group] ?? g.group }, { head: 'Points', right: true, cell: (g) => g.count }, { head: 'Off', right: true, cell: (g) => px(g.median_px) }, { head: 'Worst', cell: (g) => (g.worst ? words(g.worst) : '–') }]} />
      <Notes of={r.reasons} />
    </Section>
  );
}

export function BodiesStep(props: StepProps) {
  const { work } = props;
  const [chosen, setChosen] = useState<BodyApproach | null>(null);
  const approach = chosen ?? work.bodies.method;
  const status = useRead(`${work.id} ${approach} ${work.bodies.madeAt}`, (signal) => getBodies(work.id, approach, signal));
  const record = status.data?.record ?? null;
  const result = record?.result ?? null;
  const people = result === null ? [] : bodyPeople(result);
  const person = people.find((p) => p.key === work.current) ?? null;
  const redrawn = work.scene3d?.reprojection?.people.find((p) => p.key === work.current) ?? null;
  return (
    <Columns>
      <Column>
        <Section>
          <Segments label="Method" value={approach} options={APPROACHES.map((a) => [a, NAME[a]] as const)} onChange={setChosen} />
          <Problem text={status.error} />
          {status.data?.state === 'stale' ? <p className="note"><em>Out of date.</em> {status.data.reason}</p> : null}
          {result !== null ? <Whole result={result} /> : status.data !== null ? <p className="note">None made this way yet.</p> : null}
        </Section>
        <Make key={approach} {...props} approach={approach} onMade={status.again} />
        <Raw title="The whole record" value={record} />
      </Column>
      <Column wide={2}>
        <Section title="Everyone’s body">
          <Table label="Everyone’s body" rows={people} keyOf={(p) => p.key} current={work.current} onPick={(p) => work.pick(p.key)} columns={[
            { head: 'Who', cell: (p) => work.nameOf(p.key) },
            { head: 'Quality', right: true, cell: (p) => num(p.summary?.quality.score) },
            { head: 'Off', right: true, cell: (p) => px(p.reprojection.median_px), tip: 'From the 2D landmarks' },
            { head: 'Mask', right: true, cell: (p) => ('silhouette_iou' in p ? num(p.silhouette_iou) : '–'), tip: 'How much of their mask it covers' },
            { head: 'Height', right: true, cell: (p) => m(p.placement.stature_m) },
            { head: 'From feet', right: true, cell: (p) => m(p.placement.ground_offset_m) },
            { head: 'Sure', right: true, cell: (p) => pct(p.summary?.offside_confidence), tip: 'Of the parts that count for offside' },
            { head: 'Notes', long: true, cell: (p) => p.notes.join(' ') },
          ]} />
        </Section>
      </Column>
      {person !== null && result !== null ? (
        <>
          <Column>
            <Section title={work.nameOf(person.key)} aside={<code>{person.key}</code>}><Notes of={person.notes} /></Section>
            {result.approach === 'hybrid' ? <Fitted of={person as PersonHybrid} /> : result.approach === 'geometric' ? <Skeleton of={person as PersonSkeleton} /> : <Placed of={person as PersonBody} />}
          </Column>
          <Column wide={2}>{person.summary ? <Summary of={person.summary} /> : <Section><p className="note">These were made before it was kept how sure each part is.</p></Section>}</Column>
        </>
      ) : null}
      {redrawn !== null ? <Column><Redrawn of={redrawn} /></Column> : null}
    </Columns>
  );
}
