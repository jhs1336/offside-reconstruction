/** The Players step, measured: every detection and what was made of it, the body landmarks, and where each position came from. */
import { useState } from 'react';
import { CLASS_COLOUR, CLASS_LABEL, CLASS_ORDER, countByClass, isShown, kitGroupLabel, RULE_LABEL, runnerUp, thresholdFor } from '../../../detection/detection';
import { detectionDebugUrl, getDetectionStatus, type Detection } from '../../../detection/detection-api';
import { METHOD_LABEL } from '../../../ground/ground-api';
import { countByStatus, estimateFrameLandmarks, getPoseModels, STATUS_LABEL } from '../../../pose/pose-api';
import { sentence } from '../../format';
import { Button, Facts, NumberField, Section, Select } from '../../ui/controls';
import { at, m, num, pct, when, words } from '../format';
import type { StepProps } from '../IncidentTools';
import { setDev, useDev } from '../store';
import { Column, Columns, Notes, Problem, Raw, Table } from '../ui';
import { useAct, useRead } from '../use-read';

const changed = (d: Detection): string => [
  d.role_limited_from ? `was ${words(d.role_limited_from)}, too many of those` : null,
  d.source === 'corrected' && d.automatic_class ? `set by hand, was ${words(d.automatic_class)}` : null,
  d.source !== 'corrected' && d.network_class ? `network said ${words(d.network_class)}${d.role_rule ? `: ${RULE_LABEL[d.role_rule]}` : ''}` : null,
  d.merged_duplicates ? `${d.merged_duplicates} more merged in` : null,
].filter(Boolean).join('; ');

function Landmarks({ work, reads: { saved, again } }: StepProps) {
  const models = useRead('pose models', getPoseModels);
  const [model, setModel] = useState('');
  const { busy, error, act } = useAct();
  const result = saved.landmarks?.result ?? null;
  const counts = result === null ? null : countByStatus(result.people);
  return (
    <Section title="Body landmarks">
      <Select label="Landmark model" value={model} onChange={setModel} options={(models.data ?? []).map((p) => [p.default ? '' : p.name, `${p.name}${p.default ? ' (default)' : ''}${p.installed ? '' : ', downloads first'}${p.missing.length > 0 ? `, no ${p.missing.map(words).join(', ')}` : ''}`] as const)} />
      <div className="actions"><Button disabled={busy !== null || work.job !== null || work.detections == null} onClick={() => void act('landmarks', () => estimateFrameLandmarks(work.id, model || undefined)).then(again.landmarks)}>{busy !== null ? 'Finding them' : result === null ? 'Find landmarks' : 'Find them again'}</Button></div>
      <Problem text={error ?? models.error} />
      {result !== null && counts !== null ? (
        <>
          <Facts rows={[
            ['Model', `${result.model.name}, ${result.model.input_size.join(' × ')}`], ['Trained on', result.model.trained_on], ['Counts as seen from', num(result.model.confidence_threshold)], ['Took', `${result.elapsed_s.toFixed(2)} s on ${result.model.device}`],
            ...(['clear', 'crowded', 'sparse', 'doubtful'] as const).map((s) => [sentence(STATUS_LABEL[s]), counts[s]] as const),
          ]} />
          <Table label="Landmarks by person" rows={result.people} keyOf={(p) => p.id} current={work.current} onPick={(p) => work.pick(p.id)} columns={[
            { head: 'Who', cell: (p) => (work.byKey.has(p.id) ? work.nameOf(p.id) : p.id) },
            { head: 'Seen', right: true, cell: (p) => `${p.seen} of ${p.points.length}` },
            { head: 'On them', right: true, cell: (p) => pct(p.association.on_person), tip: 'Landmarks inside their own mask or box' },
            { head: 'On others', right: true, cell: (p) => pct(p.association.on_others) },
            { head: 'Verdict', cell: (p) => p.association.status },
          ]} />
        </>
      ) : null}
    </Section>
  );
}

export function PlayersStep(props: StepProps) {
  const { work, reads: { saved } } = props;
  const record = saved.detections;
  const result = record?.result ?? null;
  const score = useDev((s) => s.score);
  const status = useRead('detector', getDetectionStatus);
  if (result === null || record === null) return <Columns><Column><Section title="Detection"><p className="note">Nobody has been looked for yet.</p></Section></Column></Columns>;
  const { detector } = result;
  const counts = (d: Detection) => isShown(d, detector, score === null, score ?? 0.5);
  const shown = countByClass(result.detections.filter(counts));
  const members = new Map((saved.teams?.result.members ?? []).map((t) => [t.key, t]));
  const ground = saved.ground?.result ?? null;
  return (
    <Columns>
      <Column>
        <Section title="Detector">
          <Facts rows={[
            ['In use', status.data ? `${status.data.model ?? 'none'}${status.data.loaded ? ', loaded' : ''}` : '–'],
            ...detector.models.map((d) => [sentence(words(d.role)), `${d.architecture}, ${d.input_size.join(' × ')}, ${d.trained_on}`] as const),
            ['Weights', detector.models.map((d) => d.weights).join(', ')], ['Package', `${detector.package} ${detector.package_version ?? ''}`],
            ['Took', `${result.elapsed_s.toFixed(2)} s on ${detector.device}`], ['Kept from', num(detector.keep_threshold)], ['Merged from', `${num(detector.duplicate_iou)} overlap`], ['Made', when(record.created_at)], record.corrected_at ? ['Corrected', when(record.corrected_at)] : null,
          ]} />
          <Notes of={result.warnings} />
          <div className="actions">
            <Button disabled={work.job !== null || work.people.busy} onClick={() => void work.detect()}>{work.job?.id === 'detect' ? 'Looking' : 'Find everyone again'}</Button>
            <a className="button" href={detectionDebugUrl(work.id, record.created_at)} target="_blank" rel="noreferrer">Open the debug picture</a>
          </div>
        </Section>
        <Section title="Threshold">
          <div className="setting"><span>Least score</span><NumberField label="Least score" unit="" min={detector.keep_threshold} max={1} placeholder="measured" value={score} onSet={(v) => setDev({ score: v })} /></div>
          <p className="note">{score === null ? 'Each class has the one measured for it.' : 'Only for this table and what is drawn from here. Clear it to go back to the measured ones.'}</p>
          <Facts rows={CLASS_ORDER.filter((c) => detector.classes.includes(c) || shown.has(c)).map((c) => [CLASS_LABEL[c], `${shown.get(c) ?? 0} from ${num(thresholdFor(c, detector, score === null, score ?? 0.5))}`] as const)} />
        </Section>
        {result.kit_check ? (
          <Section title="Kit check">
            <Facts rows={[['Roles changed', `${result.kit_check.changed} of ${result.kit_check.people}`], ['Kits found', result.kit_check.kit_groups], ['Places on the pitch used', result.kit_check.positions ? 'yes' : 'no'], ['Rules', result.kit_check.rules.map(words).join(', ') || 'none']]} />
          </Section>
        ) : null}
        <Raw value={record} />
      </Column>
      <Column wide={3}>
        <Section title="Every detection" aside={<span className="count">{result.detections.filter(counts).length} of {result.detections.length} count</span>}>
          <Table label="Every detection" rows={[...result.detections].sort((a, b) => Number(counts(b)) - Number(counts(a)))} keyOf={(d) => d.id} current={work.current} onPick={(d) => work.pick(work.byKey.has(d.id) ? d.id : d.class_name === 'ball' ? 'ball' : d.id)} columns={[
            { head: 'ID', cell: (d) => <span className={counts(d) ? undefined : 'note'}>{d.id}</span> },
            { head: 'Called', cell: (d) => (work.byKey.has(d.id) ? work.nameOf(d.id) : '') },
            { head: 'Class', cell: (d) => <><i className="dev-swatch" style={{ background: CLASS_COLOUR[d.class_name] }} />{words(d.class_name)}</> },
            { head: 'Score', right: true, cell: (d) => d.confidence.toFixed(3) },
            { head: 'Next', cell: (d) => { const n = runnerUp(d); return n === null ? '–' : `${words(n.cls)} ${n.score.toFixed(2)}`; } },
            { head: 'Changed', long: true, cell: changed },
            { head: 'Kit', cell: (d) => kitGroupLabel(d.kit_group) },
            { head: 'Team', cell: (d) => { const t = members.get(d.id); return t?.team == null ? '–' : `${'AB'[t.team]}${t.uncertain ? '?' : ''}`; } },
            { head: 'Box', right: true, cell: (d) => `${d.box.x_min.toFixed(0)}, ${d.box.y_min.toFixed(0)} to ${d.box.x_max.toFixed(0)}, ${d.box.y_max.toFixed(0)}` },
            { head: 'Mask', right: true, cell: (d) => (d.mask ? `${d.mask.area.toLocaleString()} px` : '–'), tip: 'Pixels in it' },
          ]} />
        </Section>
      </Column>
      <Column wide={2}><Landmarks {...props} /></Column>
      <Column wide={2}>
        <Section title="Where everyone stands">
          <div className="actions"><Button disabled={work.people.busy || work.job !== null || !work.calibration} onClick={() => void work.people.findGround()}>{work.people.busy ? 'Working it out' : 'Find their feet again'}</Button></div>
          {ground !== null ? (
            <>
              <Table label="Where everyone stands" rows={ground.positions} keyOf={(p) => p.id} current={work.current} onPick={(p) => work.pick(p.id)} columns={[
                { head: 'Who', cell: (p) => (work.byKey.has(p.id) ? work.nameOf(p.id) : p.id) },
                { head: 'From', cell: (p) => `${METHOD_LABEL[p.method]}${p.method === 'feet' && p.feet_count === 1 ? ', one' : ''}` },
                { head: 'x, z', right: true, cell: (p) => at(p.pitch_m, 2) },
                { head: 'Off by', right: true, cell: (p) => `±${m(p.uncertainty_m)}` },
                { head: 'Sure', cell: (p) => p.confidence },
                { head: 'Notes', long: true, cell: (p) => p.notes.join(' ') },
              ]} />
              <Facts rows={[['Through', `the ${ground.projection.kind}`], ['Network', ground.pose_model.architecture], ['Took', `${ground.elapsed_s.toFixed(2)} s on ${ground.pose_model.device}`]]} />
              <Notes of={ground.warnings} />
              <Raw title="The whole record, with each foot" value={saved.ground} />
            </>
          ) : <p className="note">Not worked out yet.</p>}
        </Section>
      </Column>
    </Columns>
  );
}
