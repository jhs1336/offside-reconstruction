/** The Players and Teams steps. */
import type { PersonRole } from '../../detection/detection-api';
import { BALL_KEY } from '../../selection/selection';
import {
  removePerson, resetAttackDirection, resetAttackTeam, resetBall, resetBallHeight, resetOffsideRole, resetOpponentsOutOfView, resetPlacement,
  setAttackDirection, setAttackTeam, setBall, setOffsideRole, setOpponentsOutOfView,
  type OffsideRole, type ScenePerson,
} from '../../selection/selection-api';
import type { TeamId } from '../../teams/teams-api';
import { plural } from '../format';
import { byNumber } from '../people';
import { Alert, Button, Facts, IconButton, NameField, NumberField, Section, Setting } from '../ui/controls';
import { putInTeam, Settle } from './Doubts';
import { FromAbove, PeopleRows, Sides, Who } from './parts';
import { PART_LABEL, stageIn } from './plan';
import { Running } from './Running';
import type { Work, WorkProps } from './work';

/** Below this score the person is worth a look (the detector's own thresholds are lower). */
const UNSURE = 0.7;
const doubt = (p: ScenePerson) => p.origin === 'detection' && p.score !== null && p.score < UNSURE;
const memberOf = (work: Work, key: string) => work.selection?.members.find((m) => m.key === key) ?? null;

function ballWords(work: Work): string {
  const ball = work.selection?.ball ?? null;
  if (ball === null) return 'Not found';
  const state = ball.reconstruction?.state;
  if (state === 'airborne' || ball.height_m >= 0.3) return `${ball.height_m.toFixed(1)} m up`;
  return state === 'unknown' ? 'Taken as on the ground' : 'On the ground';
}

/** What the seconds round the moment say, once they have been followed. */
function Around({ work }: WorkProps) {
  const { follow, plan, video } = work;
  if (follow.running !== null && follow.running.part !== 'moment') return <p className="note">Being followed now. Who is off the ground, and how high the ball is, will show here.</p>;
  if (follow.held) {
    return (
      <>
        <p className="note">Stopped. Who is off the ground, and how high the ball is, may not be known.</p>
        <div className="actions"><Button disabled={!follow.can} onClick={follow.start}>Continue</Button></div>
      </>
    );
  }
  if (follow.error !== null) {
    return (
      <>
        <p className="note"><em>{PART_LABEL[follow.error.part]} did not work:</em> {follow.error.message}</p>
        <div className="actions"><Button disabled={!follow.can} onClick={follow.start}>Try again</Button></div>
      </>
    );
  }
  if (follow.left.length > 0) {
    if (!follow.can) return <p className="note">{video.status === 'unavailable' || video.status === 'error' ? 'The video cannot be opened, so nobody can be followed: who is off the ground is not known.' : 'Opening the video.'}</p>;
    return (
      <>
        <p className="note">Following everyone for four seconds either side shows who is off the ground and how high the ball is.</p>
        <div className="actions"><Button onClick={work.improve}>Follow the play</Button></div>
      </>
    );
  }
  if (plan === null) return <p className="note">Loading</p>;
  if (stageIn(plan, 'camera')?.state === 'failed') return <p className="note"><em>The camera could not be followed</em>, so who is off the ground is not known.</p>;
  return <p className="note">Followed for {follow.seconds === null ? 'a few' : Math.round(follow.seconds)} seconds. {follow.jumps === null ? '' : follow.jumps === 0 ? 'Nobody jumped.' : `${plural(follow.jumps, 'jump')} seen.`}</p>;
}

export function PlayersList({ work }: WorkProps) {
  const { selection, job, jobError, tool, setTool, detections } = work;
  if (selection === null) {
    return (
      <Section title="People">
        {job !== null ? <Running label={job.label} run={job.run} usual={job.usual} note={job.note} onStop={() => work.stop(job.id)} />
          : work.stopped === 'detect' && !detections ? <><p className="note">Stopped before anyone was found.</p><div className="actions"><Button onClick={() => void work.detect()}>Find everyone</Button><Button kind="quiet" onClick={() => void work.byHand()}>Place them by hand</Button></div></>
          : jobError ? (
            <Alert tone="bad" title="Nobody could be found">
              <p>{jobError.message}</p>
              <p>You can place everyone who matters yourself, and the ball.</p>
              <div className="actions"><Button onClick={() => void work.detect()}>Try again</Button><Button onClick={() => void work.byHand()}>Place them by hand</Button></div>
            </Alert>
          )
          : <p className="note">{detections ? (work.people.status?.reason ?? 'Loading') : 'Loading'}</p>}
      </Section>
    );
  }
  const people = [...selection.people].sort(byNumber);
  /** The frames around can still show a ball this frame alone does not. */
  const looking = work.follow.running !== null && (work.follow.running.part === 'ball' || work.follow.running.after.includes('ball'));
  return (
    <>
      <Section title="People" aside={<><span className="count">{people.length}</span><IconButton icon="plus" label="Add someone who was missed" on={tool?.id === 'add'} onClick={() => setTool(tool?.id === 'add' ? null : { id: 'add' })} /></>}>
        {people.length === 0 && job === null ? (
          <Alert title="Nobody is here yet">
            <p>Click where their feet meet the grass: the attackers near the line, whoever passes, and the last two defenders with their goalkeeper. Their teams come in the next step.</p>
            <Button onClick={() => setTool({ id: 'add' })}>Add someone</Button>
          </Alert>
        ) : null}
        <PeopleRows work={work} of={people} note={(p) => (work.referees.suggested.includes(p.key) ? <em>Referee?</em> : p.airborne ? 'In the air' : doubt(p) ? <em>Check</em> : p.origin === 'manual' ? 'Added' : '')} />
        <ul className="rows">
          <li>
            <button type="button" className="row" aria-pressed={work.current === BALL_KEY} onClick={() => (selection.ball === null ? setTool({ id: 'ball' }) : work.pick(BALL_KEY))}>
              <i className="ball" /><span>Ball</span><small>{selection.ball !== null ? ballWords(work) : looking ? 'Still looking' : <em>Not found: place it</em>}</small>
            </button>
          </li>
        </ul>
        {job !== null ? <Running label={job.label} run={job.run} usual={job.usual} onStop={() => work.stop(job.id)} /> : null}
      </Section>
      <Section title="The seconds around it"><Around work={work} /></Section>
    </>
  );
}

function BallDetails({ work }: WorkProps) {
  const { selection, people, id, tool, setTool } = work;
  const ball = selection?.ball ?? null;
  if (ball === null) return null;
  const r = ball.reconstruction ?? null;
  const byHand = r !== null && (r.method === 'manual' || r.method === 'manual_point_under');
  const sure = r?.sigma_m != null && r.sigma_m > 0 ? `, ±${Math.ceil(r.sigma_m * 196)} cm` : '';
  return (
    <Who work={work} actions={<IconButton icon="move" label="Move the ball" on={tool?.id === 'ball'} onClick={() => setTool(tool?.id === 'ball' ? null : { id: 'ball' })} />}>
      <Facts rows={[
        ['It is', `${ballWords(work).toLowerCase()}${byHand ? '' : sure}`],
        ['Found', ball.origin === 'detection' ? 'in this frame' : ball.origin === 'track' ? 'from the frames around it' : 'by you'],
      ]} />
      <div className="setting">
        <span>Height of its middle</span>
        <NumberField label="Height of the ball’s middle, metres" value={ball.height_m} max={40} disabled={people.busy} onSet={(h) => h !== null && void people.change(() => setBall(id, { height_m: h }))} />
      </div>
      {r?.state === 'unknown' ? <p className="note"><em>Nothing measured its height.</em> Set it, or click the grass under it.</p> : null}
      <div className="actions">
        {r !== null ? <Button onClick={() => setTool({ id: 'under' })}>Click under it</Button> : null}
        {byHand ? <Button kind="quiet" disabled={people.busy} onClick={() => void people.change(() => resetBallHeight(id))}>Undo the height</Button> : null}
        {ball.source === 'corrected' ? <Button kind="quiet" disabled={people.busy} onClick={() => void people.change(() => resetBall(id))}>{selection?.automatic_ball ? 'Back to where it was found' : 'Take it away'}</Button> : null}
      </div>
    </Who>
  );
}

const ROLES: readonly (readonly [PersonRole, string])[] = [['player', 'Player'], ['goalkeeper', 'Goalkeeper'], ['referee', 'Referee'], ['other_person', 'Someone else']];
export function PlayersDetails({ work }: WorkProps) {
  const { person: p, people, id, tool, setTool, detections, selection } = work;
  if (selection === null) return null;
  const detection = detections?.result.detections.find((d) => d.id === p?.key);
  const placing = p !== null && tool?.id === 'place';
  return (
    <>
      <Errors work={work} />
      {work.noFeet ? (
        <Section>
          <Alert title="Their feet could not be found">
            <p>Everyone stands at the bottom of their outline instead, which can be half a metre off. The ± allows for it.</p>
            <Button disabled={people.busy} onClick={() => void people.findGround()}>Try again</Button>
          </Alert>
        </Section>
      ) : null}
      {work.current === BALL_KEY ? <BallDetails work={work} /> : p !== null ? (
        <Who
          work={work}
          actions={
            <>
              <IconButton icon="move" label="Move where they stand" on={placing} onClick={() => setTool(placing ? null : { id: 'place', key: p.key })} />
              <IconButton icon="remove" label={p.origin === 'manual' ? 'Remove them' : 'Not in the game: remove'} disabled={people.busy} onClick={() => void (p.origin === 'manual' ? people.change(() => removePerson(id, p.key)) : work.changeRole(p.key, 'other_person'))} />
            </>
          }
        >
          {doubt(p) ? <p className="note"><em>Check:</em> only {Math.round(p.score! * 100)}% sure of this one.</p> : null}
          {work.referees.suggested.includes(p.key) ? (
            <>
              <p className="note"><em>Probably a referee:</em> the seconds around this frame show one. As a player, they count for the offside line.</p>
              <div className="actions"><Button disabled={people.busy} onClick={() => void work.changeRole(p.key, 'referee')}>Mark as the referee</Button></div>
            </>
          ) : null}
          {p.class_name === 'referee' && detection?.source === 'corrected' && work.referees.marked(p.key) ? <p className="note">This frame alone took them for a player. The seconds around it show a referee.</p> : null}
          {p.origin === 'detection' ? (
            <Setting label="This is a" value={p.class_name === 'person' ? 'player' : p.class_name} options={ROLES} disabled={people.busy} onChange={(v) => void work.changeRole(p.key, v as PersonRole)} onReset={detection?.source === 'corrected' ? () => void work.changeRole(p.key, null) : undefined} />
          ) : <p className="note">Added by you. They get no body in 3D, as nothing shows their outline.</p>}
          <Facts rows={[
            ['From the goal line', `${goalDistance(work, p).toFixed(1)} m`],
            [`From the ${work.side > 0 ? 'far' : 'near'} touchline`, `${p.pitch_m[1].toFixed(1)} m`],
            p.uncertainty_m !== null ? ['Could be off by', `${Math.ceil(p.uncertainty_m * 196)} cm`] : null,
            p.airborne ? ['Off the ground by', `${Math.round((p.airborne_height_m ?? 0) * 100)} cm`] : null,
          ]} />
          {p.placement_source === 'corrected' && p.origin === 'detection' ? <div className="actions"><Button kind="quiet" disabled={people.busy} onClick={() => void people.change(() => resetPlacement(id, p.key))}>Back to where they were found</Button></div> : null}
        </Who>
      ) : null}
      <FromAbove work={work} />
      <Section title="Not right at all?">
        <p className="note">Finding everyone again keeps your changes to people it finds again.</p>
        <div className="actions"><Button disabled={work.job !== null} onClick={() => void work.detect()}>Find everyone again</Button></div>
      </Section>
    </>
  );
}
/** From the goal attacked, or the nearer one while that is not known. */
function goalDistance(work: Work, p: ScenePerson): number {
  const length = work.selection!.dimensions.length;
  const { direction } = work.selection!.attack;
  const left = direction === null ? p.pitch_m[0] < length / 2 : direction === 'left';
  return left ? p.pitch_m[0] : length - p.pitch_m[0];
}

/** Something that failed, and corrections that no longer fit anyone. */
export function Errors({ work }: WorkProps) {
  const lost = work.people.status?.lost ?? 0;
  const message = work.people.error ?? (work.jobError?.id === 'detect' && work.selection !== null ? work.jobError.message : null);
  if (message === null && lost === 0) return null;
  return (
    <Section>
      {message !== null ? <Alert tone="bad" title="That did not work"><p>{message}</p></Alert> : null}
      {lost > 0 ? <Alert title={`${plural(lost, 'change')} dropped`}><p>Whoever {lost === 1 ? 'it was' : 'they were'} about was not found again.</p></Alert> : null}
    </Section>
  );
}

/** What someone is to this attack. */
export function partWords(work: Work, p: ScenePerson): string {
  const second = work.inputs?.second_last ?? null;
  if (memberOf(work, p.key)?.role === 'passer') return 'Passer';
  if (p.key === second?.key) return 'Second-last opponent';
  if (work.inputs?.opponents[0]?.key === p.key && second?.status !== 'assumed') return 'Last opponent';
  return '';
}
/** Under the heading it stands in, "opponent" goes without saying. */
export const shortPart = (work: Work, p: ScenePerson) => partWords(work, p).replace(' opponent', '');
export function TeamsList({ work }: WorkProps) {
  return <Sides work={work} note={(p) => (p.team_uncertain && p.team_source === 'automatic' ? <em>Check</em> : shortPart(work, p) || (memberOf(work, p.key)?.role === 'attacker' ? 'Attacker' : ''))} />;
}

const PARTS: readonly (readonly [string, string])[] = [['passer', 'Passer'], ['attacker', 'Attacker'], ['defender', 'Defender'], ['none', 'Not involved']];
export function TeamsDetails({ work }: WorkProps) {
  const { person: p, people, id, selection, inputs } = work;
  if (selection === null) return null;
  const { attack } = selection;
  const member = p === null ? null : memberOf(work, p.key);
  const hidden = inputs?.hidden ?? null;
  const teams = [['0', work.teamName(0)], ['1', work.teamName(1)]] as const;
  /** Who attacks is a guess, or a close call: pressing the right team settles it. */
  const guessed = attack.team_source === 'automatic' ? (work.result?.doubts ?? []).filter((d) => d.code.startsWith('attack_')) : [];
  return (
    <>
      <Errors work={work} />
      <Section title="The attack">
        <Setting
          label="Attacking team"
          value={attack.team === null ? '' : String(attack.team)}
          options={attack.team === null ? [['', 'Choose'], ...teams] : teams}
          disabled={people.busy}
          onChange={(v) => v !== '' && void people.change(() => setAttackTeam(id, Number(v) as TeamId))}
          onReset={attack.team_source === 'corrected' && attack.automatic_team !== null ? () => void people.change(() => resetAttackTeam(id)) : undefined}
        />
        <Setting
          label="Towards"
          value={attack.direction ?? ''}
          options={[...(attack.direction === null ? [['', 'Choose'] as const] : []), ['left', 'Left goal'], ['right', 'Right goal']]}
          disabled={people.busy}
          onChange={(v) => (v === 'left' || v === 'right') && void people.change(() => setAttackDirection(id, v))}
          onReset={attack.direction_source === 'corrected' && attack.automatic_direction !== null ? () => void people.change(() => resetAttackDirection(id)) : undefined}
        />
        {hidden !== null ? (
          <Setting
            label="Unseen defenders"
            value={String(Math.min(2, hidden.count))}
            options={[['0', 'None'], ['1', 'One, by the goal'], ['2', 'Two or more']]}
            disabled={people.busy}
            onChange={(v) => void people.change(() => setOpponentsOutOfView(id, Number(v)))}
            onReset={hidden.source === 'corrected' ? () => void people.change(() => resetOpponentsOutOfView(id)) : undefined}
          />
        ) : null}
        {hidden !== null && hidden.source === 'automatic' && hidden.count > 0 ? <p className="note"><em>Check:</em> the goalkeeper is taken to be out of view, nearer the goal.</p> : null}
        {attack.team === null || attack.direction === null ? <p className="note"><em>Choose both to go on.</em></p> : null}
        {guessed.map((d) => <Alert key={d.code} title="Who attacks?"><Settle work={work} doubt={d} /></Alert>)}
      </Section>
      {p !== null && work.current !== BALL_KEY ? (
        <Who work={work}>
          {p.team_uncertain && p.team_source === 'automatic' ? (
            <>
              <p className="note"><em>Check:</em> their kit is nearly as close to the other team’s.</p>
              <div className="actions"><Button disabled={people.busy} onClick={() => void putInTeam(work, p.key, p.team)}>Keep in {work.teamName(p.team)}</Button></div>
            </>
          ) : null}
          {p.team_from === 'tracks' && !p.team_uncertain && p.team_source === 'automatic' ? <p className="note">Their kit is a close call in this frame alone. The seconds around it say {work.teamName(p.team)}.</p> : null}
          {p.class_name === 'referee' ? <p className="note">A referee is on neither team. If this is a player, change it in Players.</p> : (
            <>
              <Setting label="Team" value={p.team === null ? 'none' : String(p.team)} options={[...teams, ['none', p.class_name === 'goalkeeper' ? 'By where they stand' : 'Neither']]} disabled={people.busy} onChange={(v) => void putInTeam(work, p.key, v === 'none' ? null : (Number(v) as TeamId))} onReset={p.team_source === 'corrected' && p.origin === 'detection' ? () => void people.resetTeam(p.key) : undefined} />
              <Setting label="Part in this" value={member?.role ?? 'none'} options={PARTS} disabled={people.busy} onChange={(v) => void people.change(() => setOffsideRole(id, p.key, v === 'none' ? null : (v as OffsideRole)))} onReset={member?.source === 'corrected' ? () => void people.change(() => resetOffsideRole(id, p.key)) : undefined} />
            </>
          )}
          {member?.reason && member.source === 'automatic' && partWords(work, p) === '' && member.depth_m !== null ? <Facts rows={[['From the goal line', `${member.depth_m.toFixed(1)} m`]]} /> : null}
        </Who>
      ) : null}
      <FromAbove work={work} />
      <Section title="Team names">
        {([0, 1] as const).map((t) => (
          <div key={t} className="team">
            <i className="swatch" style={{ background: work.teams.looks[t].fill }} />
            <NameField label={`Name of ${work.teams.looks[t].name}`} value={work.teamName(t)} plain={work.teams.looks[t].name} onChange={(name) => work.rename(`team${t}`, name)} />
          </div>
        ))}
      </Section>
    </>
  );
}
