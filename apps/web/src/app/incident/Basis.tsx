/** Everything the answer was made from, and whatever it had to do without. */
import type { ReactNode } from 'react';
import { bodyPeople } from '../../bodies/bodies-api';
import { plural } from '../format';
import { Button, Facts, Fold } from '../ui/controls';
import { stageIn, type StageId } from './plan';
import { warningsIn } from './warnings';
import type { Work, WorkProps } from './work';

const METHOD: Readonly<Record<string, string>> = { hybrid: 'Hybrid', appearance: 'Appearance', geometric: 'Geometric' };

/** One line for each part; `short`: something is missing, or could be better. */
function parts(work: Work): readonly { readonly name: string; readonly text: string; readonly short: boolean }[] {
  const { plan, incident, calibration, selection, follow, scene3d } = work;
  const stage = (id: StageId) => stageIn(plan, id);
  const is = (id: StageId, ...states: string[]) => states.includes(stage(id)?.state ?? '');
  const people = selection?.people ?? [];
  const found = people.filter((p) => p.origin === 'detection');
  const line = (name: string, text: string, short = false) => ({ name, text, short });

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
  const seconds = follow.seconds === null ? '' : ` for ${Math.round(follow.seconds)} s`;
  const camera = line('Camera', is('camera', 'done') ? `Followed${seconds}` : is('camera', 'failed') ? 'Could not be followed' : is('camera', 'outdated') ? 'Followed on an older pitch' : 'Not followed', !is('camera', 'done'));
  const ran = is('tracks', 'done') && is('places', 'done') && is('camera', 'done');
  const players = line('Players', ran ? `Followed, ${follow.jumps ? plural(follow.jumps, 'jump') : 'no jumps'}` : is('tracks', 'done') ? 'Followed, but not on the pitch' : 'Not followed', !ran);
  const b = selection?.ball ?? null;
  const how = b?.reconstruction?.method;
  const ball = b === null ? line('Ball', 'Not found', true)
    : line('Ball', `${b.origin === 'detection' ? 'In this frame' : b.origin === 'track' ? 'From the frames around' : b.origin === 'scan' ? (b.faint && b.source === 'automatic' ? 'Barely visible, from the search' : 'From the search') : 'Placed by you'}${how === 'trajectory' ? ', height from its path' : how === 'contact' ? ', height from who touches it' : ''}`, !is('ball', 'done'));
  const settled = people.filter((p) => p.team_from === 'tracks' && !p.team_uncertain && p.team_source === 'automatic').length;
  const close = people.filter((p) => p.team_uncertain && p.team_source === 'automatic').length;
  const teams = line('Teams', people.length > 0 && found.length === 0 ? 'Set by you' : `Kits${settled ? `, ${settled} from the frames around` : ''}${close ? `, ${plural(close, 'close call')}` : ''}`, close > 0);
  const feet = found.filter((p) => p.method === 'feet' || p.method === 'temporal' || p.method === 'clicked').length;
  const stand = line('Where they stand', found.length === 0 ? 'Where you placed them' : is('feet', 'done') ? `Feet of ${feet} of ${found.length}` : 'Not from their feet', found.length > 0 && !is('feet', 'done'));
  const record = work.bodyRecord;
  const made = scene3d?.bodies ?? null;
  const bodies = made === null || record === null
    ? line('Bodies', 'None: measured where they stand', true)
    : line('Bodies', is('bodies', 'improvable') ? 'Can be better' : `${METHOD[made.approach]}, ${bodyPeople(record.result).length} of ${found.length}${record.landmarks_created_at ? '' : ', no landmarks'}`, is('bodies', 'improvable') || record.landmarks_created_at === null);
  return [moment, pitch, camera, players, ball, teams, stand, bodies];
}

export function Basis({ work }: WorkProps) {
  if (work.plan === null) return null;
  const all = parts(work);
  const short = all.filter((p) => p.short).length;
  const warnings = warningsIn(work.plan);
  const value = (p: (typeof all)[number]): ReactNode => (p.short ? <em>{p.text}</em> : p.text);
  return (
    <>
      <Fold title="What this rests on" aside={short === 0 ? 'Everything used' : <em>{short} to look at</em>}>
        <Facts rows={all.map((p) => [p.name, value(p)] as const)} />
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
