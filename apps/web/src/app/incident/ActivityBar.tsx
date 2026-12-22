/** What is being worked on while the user goes on: one line, which opens into all of it. */
import { useKept } from '../keep';
import { Button } from '../ui/controls';
import { Icon } from '../ui/Icon';
import { activityOf, type Doing } from './activity';
import type { Work, WorkProps } from './work';

const activityIn = (work: Work) => {
  const { follow, pitch, job, people } = work;
  return activityOf({
    step: work.step.id,
    part: follow.running?.part ?? null,
    progress: follow.running?.progress ?? null,
    todo: follow.todo,
    byItself: follow.can && (work.unfinished || follow.asked),
    missing: work.selection === null ? 'people' : people.status?.inputs?.placement === 'boxes' ? 'feet' : null,
    job,
    pitch: pitch.lookingAround ? 'around' : pitch.pending && pitch.fit === null && pitch.mode === 'automatic' ? 'fitting' : null,
    bodiesQueued: work.queued,
    failed: follow.failed,
  });
};

/** 25 s, 2 min. */
const brief = (seconds: number) => (seconds < 55 ? `${Math.max(5, Math.round(seconds / 5) * 5)} s` : `${Math.round(seconds / 60)} min`);
const share = (d: Doing) => (d.progress === null || d.progress.max <= 0 ? null : Math.min(1, d.progress.value / d.progress.max));
function Bar({ of }: { readonly of: Doing }) {
  return of.progress !== null && of.progress.max > 0 ? <progress max={of.progress.max} value={of.progress.value} aria-label={of.label} /> : <progress aria-label={of.label} />;
}

export function ActivityBar({ work }: WorkProps) {
  const [open, keepOpen] = useKept('activity', false);
  const activity = activityIn(work);
  if (activity === null) return null;
  const { now, next, failed, verdict, leaving } = activity;
  // Closed, it leaves out what the open step shows itself.
  if (!open && failed.length === 0 && next.every((n) => n.when !== null) && now.every((d) => d.shownOn === work.step.id)) return null;
  const first = now.find((d) => d.shownOn !== work.step.id) ?? now[0];
  const lost = failed.length === 0 ? '' : failed.length === 1 ? `${failed[0].label} did not work` : `${failed.length} parts did not work`;
  const more = [now.length > 1 ? `${now.length - 1} more running` : '', next.length > 0 ? `${next.length} after ${now.length > 1 ? 'these' : 'this'}` : '', first ? lost : ''].filter(Boolean).join(', ');
  /** What follows, by what it waits for besides its turn. */
  const groups = [...new Set(next.map((n) => n.when))].map((when) => [when, next.filter((n) => n.when === when)] as const);
  return (
    <section className="behind" aria-label="What is running" data-open={open || undefined}>
      <button type="button" className="behind__head" aria-expanded={open} onClick={() => keepOpen((o) => !o)}>
        <span role="status">{first?.label ?? (next.some((n) => n.when === null) ? 'About to start' : lost)}</span>
        <Icon name="down" />
        {more ? <small>{more}</small> : null}
      </button>
      {!open ? (first ? <div className="working"><Bar of={first} /></div> : null) : (
        <div className="behind__all">
          <p className="behind__verdict" data-wait={verdict.wait || undefined}><strong>{verdict.title}</strong>{verdict.text}</p>
          {now.length > 0 ? <h3>Running now</h3> : null}
          <ul>
            {now.map((d) => {
              const part = share(d);
              const left = d.usual === null ? null : part === null ? `usually ${brief(d.usual)}` : `${brief(d.usual * (1 - part))} left`;
              return (
                <li key={d.id}>
                  <p>{d.label}<small>{left}</small></p>
                  <div className="working"><Bar of={d} /></div>
                  <p className="note">{d.why}</p>
                </li>
              );
            })}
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
          {leaving !== null ? <p className="note behind__leaving">{leaving}</p> : null}
        </div>
      )}
    </section>
  );
}
