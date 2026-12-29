/** What is being worked on while the user goes on: one line, which opens into all of it. */
import { useKept } from '../keep';
import { Button } from '../ui/controls';
import { Icon } from '../ui/Icon';
import { activityOf, allLeft } from './activity';
import { brief, JUST_STARTED, timeText } from './run';
import { Bar, Running, useNow } from './Running';
import { warningsIn } from './warnings';
import type { Work, WorkProps } from './work';

const activityIn = (work: Work) => {
  const { follow, pitch, job, people } = work;
  return activityOf({
    step: work.step.id,
    part: follow.running?.part ?? null,
    run: follow.running?.run ?? JUST_STARTED,
    todo: follow.todo,
    byItself: follow.can && (work.unfinished || follow.asked),
    missing: work.selection === null ? 'people' : people.status?.inputs?.placement === 'boxes' && !work.noFeet ? 'feet' : null,
    job,
    ahead: work.ahead.making,
    pitch: pitch.lookingAround ? 'around' : pitch.pending && pitch.fit === null && pitch.mode === 'automatic' ? 'fitting' : null,
    bodiesQueued: work.queued,
    bodiesUsual: work.queuedUsual,
    held: follow.held,
    failed: follow.failed,
  });
};

export function ActivityBar({ work }: WorkProps) {
  const [open, keepOpen] = useKept('activity', false);
  const activity = activityIn(work);
  const now = useNow(activity !== null && activity.now.length > 0);
  if (activity === null) return null;
  const { now: running, next, failed, held, verdict, leaving } = activity;
  // Closed, it leaves out what the open step shows itself.
  if (!open && failed.length === 0 && !held && next.every((n) => n.when !== null) && running.every((d) => d.shownOn === work.step.id)) return null;
  const first = running.find((d) => d.shownOn !== work.step.id) ?? running[0];
  const time = first === undefined ? null : timeText(first.run, first.usual, now);
  const all = allLeft(activity, now);
  /** What the parts made so far came with. */
  const warnings = warningsIn(work.plan);
  const lost = failed.length === 0 ? '' : failed.length === 1 ? `${failed[0].label} did not work` : `${failed.length} parts did not work`;
  const more = [time ?? '', running.length > 1 ? `${running.length - 1} more running` : '', next.length === 0 ? '' : held ? `${next.length} not made yet` : `${next.length} after ${running.length > 1 ? 'these' : 'this'}`, first || held ? lost : ''].filter(Boolean).join(', ');
  /** What follows, by what it waits for besides its turn. */
  const groups = [...new Set(next.map((n) => n.when))].map((when) => [when, next.filter((n) => n.when === when)] as const);
  return (
    <section className="behind" aria-label="What is running" data-open={open || undefined}>
      <button type="button" className="behind__head" aria-expanded={open} onClick={() => keepOpen((o) => !o)}>
        <span role="status">{first?.label ?? (held ? 'Stopped' : next.some((n) => n.when === null) ? 'About to start' : lost)}</span>
        <Icon name="down" />
        {more ? <small>{more}</small> : null}
      </button>
      {!open ? (first ? <div className="working"><Bar label={first.label} run={first.run} /></div> : null) : (
        <div className="behind__all">
          <p className="behind__verdict" data-wait={verdict.wait || undefined}><strong>{verdict.title}</strong>{verdict.text}</p>
          {held ? <div className="actions"><Button kind="main" disabled={!work.follow.can} onClick={work.follow.start}>Continue</Button></div> : null}
          {running.length > 0 ? <h3>Running now{all === null ? null : <small>{brief(all)} in all</small>}</h3> : null}
          <ul>
            {running.map((d) => (
              <li key={d.id}>
                <Running label={d.label} run={d.run} usual={d.usual} onStop={() => work.stop(d.id)} />
                <p className="note">{d.why}</p>
              </li>
            ))}
          </ul>
          {groups.map(([when, parts]) => (
            <div key={when ?? ''}>
              <h3>{when ?? (parts.length > 1 ? 'Then, in this order' : 'Then')}</h3>
              <ol>{parts.map((n) => <li key={n.id} data-tip={n.why}>{n.label}<small>{n.usual === null ? null : brief(n.usual)}</small></li>)}</ol>
            </div>
          ))}
          {failed.length > 0 ? (
            <div>
              <h3>Did not work</h3>
              {failed.map((f) => <p key={f.id}><em>{f.label}</em> <span className="note">{f.message}</span></p>)}
              <div className="actions"><Button disabled={!work.follow.can} onClick={work.follow.start}>Try again</Button></div>
            </div>
          ) : null}
          {warnings.length > 0 ? (
            <div>
              <h3>Warnings</h3>
              {warnings.map((w) => <p key={w.about + w.text} className="note"><em>{w.about}:</em> {w.text}</p>)}
            </div>
          ) : null}
          {leaving !== null ? <p className="note behind__leaving">{leaving}</p> : null}
        </div>
      )}
    </section>
  );
}
