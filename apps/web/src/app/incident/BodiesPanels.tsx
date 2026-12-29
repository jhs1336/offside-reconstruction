import { useState } from 'react';
import { bodyPeople, type BodyApproach, type BodyPeople } from '../../bodies/bodies-api';
import { checksOf } from '../../scene/final-scene';
import type { ScenePerson } from '../../selection/selection-api';
import { GROUP_LABEL } from '../../world/reprojection';
import { duration, plural } from '../format';
import { Alert, Button, Facts, IconButton, Section, Setting, useElapsed } from '../ui/controls';
import { Running } from './Running';
import { Sides, Who } from './parts';
import { stageIn, type StageId } from './plan';
import { MadeWith, Ran } from './Past';
import { stepIndex } from './steps';
import type { Work, WorkProps } from './work';

const METHODS: readonly (readonly [BodyApproach, string])[] = [['hybrid', 'Hybrid'], ['appearance', 'Appearance'], ['geometric', 'Geometric']];
const METHOD_NOTE: Readonly<Record<BodyApproach, string>> = {
  hybrid: 'Matches both the video and the pitch, and suits most clips.',
  appearance: 'Looks most like the player. It can stand a little off the pitch.',
  geometric: 'Made from the joints seen alone, as a plain figure. Needs no graphics card.',
};
const FRAMES = [['0', 'This one'], ['2', 'Two either side'], ['4', 'Four either side']] as const;
const redrawn = (work: Work, key: string) => work.scene3d?.reprojection?.people.find((p) => p.key === key && p.source === 'body') ?? null;
/** Something about their body that does not fit with the rest. */
const doubtful = (work: Work, key: string) =>
  ['check', 'inconsistent'].includes(redrawn(work, key)?.verdict ?? '') || (work.scene3d !== null && checksOf(work.scene3d, key).some((c) => c.severity === 'warning'));

export function BodiesList({ work }: WorkProps) {
  const note = (p: ScenePerson) => {
    if (!work.hasBodies) return '';
    const r = redrawn(work, p.key);
    if (r === null) return work.scene3d === null ? '' : 'No body';
    return doubtful(work, p.key) ? <em>Check</em> : r.median_px === null ? '' : `${r.median_px.toFixed(1)} px`;
  };
  return <Sides work={work} note={note} />;
}

export function BodiesDetails({ work, method, onMethod }: WorkProps & { readonly method: BodyApproach; readonly onMethod: (m: BodyApproach) => void }) {
  const { bodies, job, jobError, person: p, people, follow, queued } = work;
  const [who, setWho] = useState<BodyPeople>('all');
  const elapsed = useElapsed(work.building);
  const built = work.progress.bodies;
  if (work.building && job !== null) {
    return (
      <Section title="Rebuilding in 3D" aside={<span className="count">{duration(elapsed)}</span>}>
        <Running label={job.label} run={job.run} usual={job.usual} onStop={() => work.stop(job.id)} />
        <p className="note">You can look round the other steps. Changing people or the pitch now would leave the bodies out of date.</p>
      </Section>
    );
  }
  if (queued) {
    return (
      <Section title="Rebuilding in 3D">
        <p className="note">This starts by itself when the play has been followed. Who is off the ground decides where their body goes.</p>
        <div className="actions"><Button kind="quiet" onClick={work.cancelRebuild}>Do not rebuild</Button>{built ? null : <Button kind="quiet" tip="Everyone is measured where they stand, which is much less exact" onClick={work.goWithoutBodies}>Go on without them</Button>}</div>
      </Section>
    );
  }
  if (work.noBodies !== null) {
    return (
      <>
        <Section>
          <Alert title="There will be no bodies here">
            <p>{work.noBodies} Everyone is measured where they stand, which is much less exact.</p>
            {work.selection?.camera === null ? <Button onClick={() => work.goTo(stepIndex('pitch'))}>Go to Pitch</Button> : null}
          </Alert>
        </Section>
        <Ran work={work} />
      </>
    );
  }
  const made = bodies.current.includes(method);
  // The frames around can only be used once the camera and the players have been followed through them.
  const followed = method === 'hybrid' && ['camera', 'tracks'].every((s) => stageIn(work.plan, s as StageId)?.state === 'done');
  const how = (
    <Section title="How they are rebuilt" aside={built && made ? <IconButton icon="redo" label="Rebuild everyone again" onClick={() => work.rebuild(method, who)} /> : null}>
      <Setting
        label="Method"
        value={method}
        options={METHODS}
        disabled={people.busy}
        onChange={(v) => {
          const next = v as BodyApproach;
          onMethod(next);
          // Made before: only what everyone is measured on changes.
          if (bodies.current.includes(next)) void work.measureOn(next, bodies.current);
        }}
      />
      <Setting label="Who" value={who} options={[['all', 'Everyone'], ['roles', 'Those involved']]} onChange={(v) => setWho(v as BodyPeople)} />
      {followed ? <Setting label="Frames used" value={String(work.bodyFrames)} options={FRAMES} onChange={(v) => work.setBodyFrames(Number(v))} /> : null}
      <p className="note">{METHOD_NOTE[method]}</p>
      {followed && work.bodyFrames > 0 ? <p className="note">The frames around steady everyone’s size and place, and fill in arms and legs hidden for a moment. It is slower, and has not been shown to be more exact.</p> : null}
      {built && !made && bodies.stale === null ? <div className="actions"><Button kind="main" onClick={() => work.rebuild(method, who)}>Rebuild this way</Button></div> : null}
      {follow.running !== null && follow.running.part !== 'moment' ? <p className="note">The play is still being followed. Rebuilding starts when that is done, as it shows who is off the ground.</p> : null}
    </Section>
  );
  const failed = jobError?.id === 'bodies' ? (
    <Section>
      <Alert tone="bad" title="The bodies were not made">
        <p>{jobError.message}</p>
        <div className="actions">
          <Button onClick={() => work.rebuild(method, who)}>Try again</Button>
          {method !== 'geometric' ? (
            <Button
              tip={METHOD_NOTE.geometric}
              onClick={() => {
                onMethod('geometric');
                work.rebuild('geometric', who);
              }}
            >
              Use Geometric
            </Button>
          ) : null}
          {built ? <Button tip="Everyone is measured where they stand, which is much less exact" onClick={work.goWithoutBodies}>Go on without them</Button> : null}
        </div>
      </Alert>
    </Section>
  ) : null;
  if (!built) {
    return (
      <>
        {failed}
        {how}
        <Section title="Without bodies">
          <p className="note">Everyone is then measured where they stand, which is much less exact: expect a range two to three times as wide.</p>
          <div className="actions"><Button kind="quiet" onClick={work.goWithoutBodies}>Go on without them</Button></div>
        </Section>
        <MadeWith work={work} />
        <Ran work={work} />
      </>
    );
  }
  const r = p === null ? null : redrawn(work, p.key);
  const summary = p === null ? null : bodyOf(work, p.key);
  const groups = (r?.groups ?? []).filter((g) => g.median_px !== null);
  const most = Math.max(1, ...groups.map((g) => g.median_px!));
  const checks = p === null || work.scene3d === null ? [] : checksOf(work.scene3d, p.key);
  const unloaded = work.hasBodies && work.meshes === null ? work.scene.error : null;
  return (
    <>
      {failed}
      {unloaded !== null ? <Section><Alert tone="bad" title="The bodies could not be loaded"><p>{unloaded}</p><Button onClick={work.scene.reload}>Try again</Button></Alert></Section> : null}
      {p !== null ? (
        <Who work={work}>
          {r === null ? <p className="note">{work.scene3d === null || work.meshes === null && work.hasBodies ? 'Loading the bodies.' : !work.hasBodies ? 'Rebuild everyone to see how well they match.' : p.origin === 'manual' ? 'Added by hand, so there is no outline to make a body from.' : 'No body was made for them.'}</p> : (
            <Facts rows={[
              r.median_px !== null ? ['Typically off by', `${r.median_px.toFixed(1)} px`] : null,
              r.silhouette_iou !== null ? ['Outline overlap', `${Math.round(r.silhouette_iou * 100)}%`] : null,
              summary?.offside_confidence != null ? ['Sure of the parts that count', `${Math.round(summary.offside_confidence * 100)}%`] : null,
              summary ? ['Height', `${summary.scale.stature_m.toFixed(2)} m`] : null,
            ]} />
          )}
          {r?.reasons.length && r.verdict !== 'consistent' ? <p className="note"><em>Check:</em> {r.reasons.join(' ')}</p> : null}
          {checks.map((c) => <p key={c.detail} className="note"><em>Check:</em> {c.detail}</p>)}
        </Who>
      ) : null}
      {groups.length ? (
        <Section title="Off the video by">
          <ul className="amounts amounts--bars">
            {groups.map((g) => <li key={g.group}><span>{GROUP_LABEL[g.group] ?? g.group}</span><i><b style={{ width: `${(g.median_px! / most) * 100}%` }} /></i><span>{g.median_px!.toFixed(1)} px</span></li>)}
          </ul>
        </Section>
      ) : null}
      {work.hasBodies && work.scene3d?.bodies && work.scene3d.bodies.count < (work.selection?.people.length ?? 0) ? <Section><p className="note">{plural((work.selection?.people.length ?? 0) - work.scene3d.bodies.count, 'person has', 'people have')} no body: a plain figure stands in for them.</p></Section> : null}
      {how}
      <MadeWith work={work} />
      <Ran work={work} />
    </>
  );
}
/** The body's own summary: how sure each part is, how tall. */
function bodyOf(work: Work, key: string) {
  const record = work.bodyRecord;
  return record === null ? null : (bodyPeople(record.result).find((b) => b.key === key)?.summary ?? null);
}
