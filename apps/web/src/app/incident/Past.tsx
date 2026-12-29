/** What an incident had before: its earlier answers, beside the one it has now, and everything that has run for it and with which models. */
import { useState } from 'react';
import { getHistory, type PastAnswer } from '../../offside/offside-api';
import { listJobs, type Job } from '../../projects/projects-api';
import { pastVerdictOf, plural, plusMinus, signed, whenText } from '../format';
import { Button, Facts, Fold } from '../ui/controls';
import type { StageId } from './plan';
import { useRead } from './use-read';
import type { WorkProps } from './work';

/** 0.4 s, 12 s, 3 min 5 s. */
function took(from: string | null, to: string | null): string | null {
  if (from === null || to === null) return null;
  const s = Math.max(0, (Date.parse(to) - Date.parse(from)) / 1000);
  if (s < 9.95) return `${s.toFixed(1)} s`;
  const whole = Math.round(s);
  return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min${whole % 60 ? ` ${whole % 60} s` : ''}`;
}

/** The line says itself where it was. */
const inShort = (change: string) => change.replace(/The boundary is at x [\d.]+ m\./, 'You moved the line.');
function Answer({ work, past, first }: WorkProps & { readonly past: PastAnswer; readonly first: boolean }) {
  const { attacker } = work;
  const then = attacker === null ? null : (past.margins.find((m) => m.key === attacker.key) ?? null);
  return (
    <li aria-current={past.current || undefined}>
      <header>
        <span>{past.current ? 'Now' : whenText(past.made_at)}</span>
        <strong>{then === null ? 'Not measured' : signed(then.margin_m)}</strong>
        {then === null ? null : <small>{plusMinus(then.range_m)}</small>}
      </header>
      <p>{then === null ? '' : `${pastVerdictOf(then)}. `}{past.line_goal_distance_m === null ? 'There was no line.' : `Line ${past.line_goal_distance_m.toFixed(2)} m from the goal.`}</p>
      {past.back_to !== null ? <p>You went back to {whenText(past.back_to)}.</p> : null}
      <ul>{first ? <li>The first answer</li> : past.back_to !== null ? null : past.changes.length === 0 ? <li>Worked out again</li> : past.changes.map((c) => <li key={c}>{work.say(inShort(c))}</li>)}</ul>
      {past.corrected === 'other' ? <Button kind="quiet" disabled={work.settling} tip="Your corrections are set as they were then" onClick={() => void work.returnTo(past)}>Go back to this</Button> : null}
      {past.corrected === 'unknown' && !past.current ? <p>Only to look at: it is from before your corrections were kept with each answer.</p> : null}
    </li>
  );
}
/** How the answer for whoever is picked has changed, and with what. Only there once it has. */
export function EarlierAnswers({ work }: WorkProps) {
  const { offside, scene, people, bodies, attacker } = work;
  const settled = offside !== null && !scene.busy && !people.busy && bodies.stale === null;
  const { value: all } = useRead(offside, settled ? (signal) => getHistory(work.id, signal) : null);
  if (all === null || all.length < 2) return null;
  const { returned } = work;
  return (
    <Fold title="Earlier answers" aside={String(all.length - 1)}>
      {returned?.error ? <p className="note" role="alert"><em>That did not work:</em> {returned.error}</p> : null}
      {returned?.lost ? <p className="note"><em>{plural(returned.lost, 'correction')} could not be put back:</em> the people they were about are not found any more.</p> : null}
      {attacker !== null ? <p className="note">For {work.nameOf(attacker.key)}, the newest first. Pick another attacker to see theirs.</p> : null}
      <ol className="past">{all.map((past, i) => <Answer key={past.number} work={work} past={past} first={i === all.length - 1} />)}</ol>
    </Fold>
  );
}

const KIND: Readonly<Record<Job['kind'], string>> = { refresh: 'Making it again with the current models', calibration: 'Fitting the pitch', detection: 'Finding everyone and the ball', tracking: 'Following the play', preview: 'Building quick bodies', preparation: 'Getting the 3D ready', reconstruction: 'Rebuilding in 3D' };
/** Following is one job for each part, and says which. */
const labelOf = (j: Job) => (j.kind === 'tracking' && j.stages.length === 1 ? j.stages[0].label : KIND[j.kind]);
/** Those a job had nothing to do for are left out: they made no part. */
const stagesOf = (j: Job) => (j.stages.length < 2 ? undefined : j.stages.filter((s) => j.kind !== 'refresh' || s.id !== null).map((s) => `${s.label}: ${took(s.started_at, s.finished_at) ?? 'not finished'}`).join('. '));
/** In the user's words, in the order they are made in. */
const MADE: readonly (readonly [StageId, string])[] = [
  ['pitch', 'Pitch'], ['people', 'Players and ball'], ['feet', 'Where they stand'], ['camera', 'Camera'], ['tracks', 'Following the players'], ['ball', 'Following the ball'], ['landmarks', 'Heads, hands and feet'], ['bodies', 'Bodies'],
];
const MODELS = { current: 'Current', replaced: 'Older', unknown: 'Not recorded' } as const;
/** Whether what is here was made by the models in use now, and the way to make again what was not. */
export function MadeWith({ work }: WorkProps) {
  const stages = MADE.flatMap(([id, label]) => {
    const state = work.plan?.stages.find((s) => s.id === id)?.models_state;
    return state ? [{ id, label, state }] : [];
  });
  if (stages.length === 0) return null;
  const old = stages.filter((s) => s.state === 'replaced');
  const failed = work.jobError?.id === 'refresh' ? work.jobError.message : null;
  return (
    <Fold title="Model versions" aside={old.length > 0 ? `${old.length} older` : undefined}>
      <Facts rows={stages.map((s) => [s.label, s.state === 'replaced' ? <em key={s.id}>{MODELS.replaced}</em> : MODELS[s.state]] as const)} />
      {failed !== null ? <p className="note" role="alert"><em>That did not work:</em> {failed}</p> : null}
      {old.length > 0 ? (
        <>
          <p className="note">The older ones were made by a model that has been replaced since. They can be made again, with your corrections kept. The answer you have now stays in Earlier answers.</p>
          <div className="actions"><Button disabled={work.settling} onClick={() => void work.refresh()}>Make them again</Button></div>
        </>
      ) : null}
      {stages.some((s) => s.state === 'unknown') ? <p className="note">Not recorded: made before this was kept, so it may be either.</p> : null}
    </Fold>
  );
}

export function Ran({ work }: WorkProps) {
  const [open, setOpen] = useState(false);
  const now = `${work.job?.id} ${work.follow.running?.part}`;
  const { value: jobs, error } = useRead(now, open ? (signal) => listJobs(work.id, signal) : null);
  const ended = (jobs ?? []).filter((j) => j.state !== 'queued' && j.state !== 'running');
  return (
    <Fold title="What has run" onOpen={setOpen}>
      {error !== null ? <p className="note"><em>{error}</em></p> : jobs === null ? <p className="note">Loading</p> : ended.length === 0 ? <p className="note">Nothing yet, or it was before this was kept.</p> : null}
      <ol className="past">
        {ended.map((j) => (
          <li key={j.id} data-tip={stagesOf(j)}>
            <header><span>{labelOf(j)}</span><small>{took(j.started_at, j.finished_at)}</small></header>
            <p>{whenText(j.created_at)}{j.state === 'cancelled' ? ', stopped' : ''}</p>
            {j.state === 'failed' ? <p><em>Did not work.</em> {j.error}</p> : null}
          </li>
        ))}
      </ol>
    </Fold>
  );
}
