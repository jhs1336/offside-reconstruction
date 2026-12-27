/** Everything the answer was made from, and whatever it had to do without. */
import type { ReactNode } from 'react';
import { bodyPeople } from '../../bodies/bodies-api';
import { resetBall, resetOpponentsOutOfView, takeBack } from '../../selection/selection-api';
import { plural } from '../format';
import { Button, Facts, Fold } from '../ui/controls';
import { ballConfirmed, Confirmables, unseenConfirmed } from './Doubts';
import { stageIn, type StageId } from './plan';
import { weakest, type Quality, type QualityStage } from './quality';
import { warningsIn } from './warnings';
import type { Work, WorkProps } from './work';

const METHOD: Readonly<Record<string, string>> = { hybrid: 'Hybrid', appearance: 'Appearance', geometric: 'Geometric' };

interface Part {
  readonly name: string;
  readonly text: string;
  /** Something is missing, or could be better. */
  readonly short: boolean;
  /** What of the backend's judgement it stands for. */
  readonly judged: readonly QualityStage[];
}
/** One line for each part. */
function parts(work: Work): readonly Part[] {
  const { plan, incident, calibration, selection, follow, scene3d } = work;
  const stage = (id: StageId) => stageIn(plan, id);
  const is = (id: StageId, ...states: string[]) => states.includes(stage(id)?.state ?? '');
  const people = selection?.people ?? [];
  const found = people.filter((p) => p.origin === 'detection');
  const line = (name: string, text: string, short = false) => ({ name, text, short, judged: JUDGED[name] });

  const moment = work.suggestedMoment
    ? line('Moment', `A touch ${plural(Math.abs(work.suggestedMoment.offset), 'frame')} ${work.suggestedMoment.offset < 0 ? 'earlier' : 'later'}`, true)
    : line('Moment', incident?.selection_method === 'automatic_candidate_confirmed' ? 'A pass that was found' : is('moment', 'done') && stage('moment')?.reason === null ? 'Yours, checked' : 'Chosen by you');
  const lines = calibration?.validation?.lines?.length ?? calibration?.automatic?.markings.length ?? 0;
  const against = work.result?.doubts?.find((d) => d.code.startsWith('pitch_'));
  const pitch = line(
    'Pitch',
    against !== undefined ? (against.withholds === 'none' ? 'Uncertain' : 'Cannot be relied on')
      : is('pitch', 'improvable') ? 'Can be better'
      : calibration?.method === 'manual_correspondences' ? 'Lines drawn by hand'
        : `${plural(lines, 'line')} found${calibration?.automatic?.hypothesis === 'track' ? ', and the frames around' : ''}`,
    is('pitch', 'improvable') || against !== undefined,
  );
  const count = line('People', `${found.length} found${people.length > found.length ? `, ${people.length - found.length} added by you` : ''}`);
  const seconds = follow.seconds === null ? '' : ` for ${Math.round(follow.seconds)} s`;
  const camera = line('Camera', is('camera', 'done') ? `Followed${seconds}` : is('camera', 'failed') ? 'Could not be followed' : is('camera', 'outdated') ? 'Followed on an older pitch' : 'Not followed', !is('camera', 'done'));
  const ran = is('tracks', 'done') && is('places', 'done') && is('camera', 'done');
  const players = line('Players', ran ? `Followed, ${follow.jumps ? plural(follow.jumps, 'jump') : 'no jumps'}` : is('tracks', 'done') ? 'Followed, but not on the pitch' : 'Not followed', !ran);
  const b = selection?.ball ?? null;
  const how = b?.reconstruction?.method;
  const ball = b === null ? line('Ball', 'Not found', true)
    : line('Ball', `${b.origin === 'detection' ? 'In this frame' : b.origin === 'track' ? 'From the frames around' : b.origin === 'scan' ? (b.faint && b.source === 'automatic' ? 'Barely visible, from the search' : 'From the search') : 'Placed by you'}${how === 'trajectory' ? ', height from its path' : how === 'contact' ? ', height from who touches it' : ''}`, !is('ball', 'done'));
  const settled = people.filter((p) => p.team_from === 'tracks' && !p.team_uncertain && p.team_source === 'automatic').length;
  const close = people.filter((p) => p.team_uncertain && p.team_source === 'automatic' && p.confirmed !== 'said').length;
  const teams = line('Teams', people.length > 0 && found.length === 0 ? 'Set by you' : `Kits${settled ? `, ${settled} from the frames around` : ''}${close ? `, ${plural(close, 'close call')}` : ''}`, close > 0);
  const feet = found.filter((p) => p.method === 'feet' || p.method === 'temporal' || p.method === 'clicked').length;
  const stand = line('Where they stand', found.length === 0 ? 'Where you placed them' : is('feet', 'done') ? `Feet of ${feet} of ${found.length}` : 'Not from their feet', found.length > 0 && !is('feet', 'done'));
  const record = work.bodyRecord;
  const made = scene3d?.bodies ?? null;
  const bodies = made === null || record === null
    ? line('Bodies', 'None: measured where they stand', true)
    : line('Bodies', is('bodies', 'improvable') ? 'Can be better' : `${METHOD[made.approach]}, ${bodyPeople(record.result).length} of ${found.length}${record.landmarks_created_at ? '' : ', no landmarks'}`, is('bodies', 'improvable') || record.landmarks_created_at === null);
  return [moment, pitch, count, teams, stand, bodies, ball, camera, players];
}
const JUDGED: Readonly<Record<string, readonly QualityStage[]>> = {
  Moment: ['moment'], Pitch: ['pitch'], People: ['people'], Camera: ['camera'], Players: ['tracks', 'places'], Ball: ['ball'],
  Teams: ['teams'], 'Where they stand': ['feet'], Bodies: ['bodies', 'landmarks'],
};

/** A part's score, with what it is weakest in as its tip. */
function Score({ work, quality, part }: WorkProps & { readonly quality: Quality | null; readonly part: Part }) {
  // Landmarks only help the bodies, and are judged there.
  const q = weakest(quality, ...part.judged.filter((s) => s !== 'landmarks'));
  if (q === null) return null;
  const why = work.say(q.factors[0].text);
  return <b className="score" data-level={q.level} data-aside={!q.matters || undefined} data-tip={why} aria-label={`${q.score} of 100: ${why}`}>{q.score}</b>;
}

export function Basis({ work }: WorkProps) {
  if (work.plan === null) return null;
  return <Rests work={work} />;
}
function Rests({ work }: WorkProps) {
  const { quality, people } = work;
  const { id } = work;
  /** What was confirmed, and how to take it back. */
  const said: readonly (readonly [string, () => ReturnType<typeof takeBack>])[] = [
    ...(people.status?.confirmed?.pitch === 'said' ? [['The pitch', () => takeBack(id, 'pitch')] as const] : []),
    ...(people.status?.confirmed?.everyone === 'said' ? [['Everyone has a label', () => takeBack(id, 'everyone')] as const] : []),
    ...(ballConfirmed(work) ? [['The ball', () => resetBall(id)] as const] : []),
    ...(unseenConfirmed(work) ? [['Defenders out of the picture', () => resetOpponentsOutOfView(id)] as const] : []),
    ...(work.selection?.people ?? []).filter((p) => p.confirmed === 'said').map((p) => [`${work.nameOf(p.key)}${p.team === null ? '' : `, ${work.teamName(p.team)}`}`, () => takeBack(id, 'person', p.key)] as const),
  ];
  // Two at most, and only what is a good part of it.
  const lowered = (quality?.losses ?? []).filter((x) => x.share >= 0.15).slice(0, 2);
  const raises = (quality?.raises ?? []).slice(0, 3);
  const all = parts(work);
  const short = all.filter((p) => p.short).length;
  const warnings = warningsIn(work.plan);
  const value = (p: Part): ReactNode => <>{p.short ? <em>{p.text}</em> : p.text}<Score work={work} quality={quality} part={p} /></>;
  const aside = quality === null ? (short === 0 ? 'Everything used' : <em>{short} to look at</em>)
    : quality.verdict === 'enough' ? `${quality.score} of 100` : quality.verdict === 'limited' ? <em>{quality.score} of 100</em> : <em>Not enough to go on</em>;
  return (
    <>
      <Fold title="Reconstruction quality" aside={aside}>
        <Facts rows={all.map((p) => [p.name, value(p)] as const)} />
        {lowered.length > 0 ? <p className="note"><em>What lowers it most:</em> {lowered.map((x) => `${work.say(x.text)}.`).join(' ')}</p> : null}
        {raises.length > 0 ? (
          <>
            <p className="note"><em>Confirm what you can see is right to raise it:</em></p>
            <Confirmables work={work} checks={raises} />
          </>
        ) : null}
        {said.length > 0 ? (
          <Facts rows={said.map(([name, undo]) => [`Confirmed: ${name}`, <Button key={name} kind="quiet" disabled={people.busy} onClick={() => void people.change(undo)}>Undo</Button>] as const)} />
        ) : null}
        {work.improvement !== null ? (
          <>
            <p className="note"><em>{work.say(work.improvement.text)}</em></p>
            <div className="actions"><Button onClick={work.improve}>{work.improvement.act}</Button></div>
          </>
        ) : null}
      </Fold>
      {warnings.length > 0 ? (
        <Fold title="Warnings" aside={String(warnings.length)}>
          {warnings.map((w) => <p key={w.about + w.text} className="note"><em>{w.about}:</em> {w.text}</p>)}
        </Fold>
      ) : null}
    </>
  );
}
