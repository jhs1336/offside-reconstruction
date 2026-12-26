/** The user's own conclusion: what they decide, why, and a page of it to keep or pass on. */
import { useState } from 'react';
import type { AttackerMargin } from '../../offside/offside-api';
import { decide, getVerdict, undecide, type Decision, type VerdictStatus } from '../../offside/verdict-api';
import { DECISION, messageOf, signed, whenText } from '../format';
import { Alert, Button, Section, Segments } from '../ui/controls';
import { useRead } from './use-read';
import type { WorkProps } from './work';

const CHOICES = [['offside', 'Offside'], ['onside', 'Onside'], ['unclear', 'Too close']] as const satisfies readonly (readonly [Decision, string])[];

export function Decide({ work, a, onReport }: WorkProps & { readonly a: AttackerMargin; readonly onReport: (about: string) => Promise<void> }) {
  const { offside, scene, people, bodies, id } = work;
  const settled = offside !== null && !scene.busy && !people.busy && bodies.stale === null;
  /** What was said last, with the answer it was said of: a newer answer is asked about again. */
  const [own, setOwn] = useState<{ readonly of: unknown; readonly status: VerdictStatus } | null>(null);
  const read = useRead(offside, settled ? (signal) => getVerdict(id, signal) : null);
  const status = own !== null && own.of === offside ? own.status : read.value;
  const [editing, setEditing] = useState(false);
  const [choice, setChoice] = useState<Decision | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState<'deciding' | 'report' | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (status === null) return read.error === null ? null : <Section title="Your decision"><p className="note"><em>{read.error}</em></p></Section>;
  const { verdict, changed, now } = status;

  const run = async (what: 'deciding' | 'report', act: () => Promise<unknown>) => {
    setBusy(what);
    setError(null);
    try {
      await act();
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setBusy(null);
    }
  };
  const say = (request: () => Promise<VerdictStatus>) => run('deciding', async () => {
    setOwn({ of: offside, status: await request() });
    setEditing(false);
    setChoice(null);
    setNote(null);
  });
  const problem = error !== null ? <Alert tone="bad" title="That did not work"><p>{error}</p></Alert> : null;

  if (verdict !== null && !editing) {
    const { answer } = verdict;
    return (
      <Section title="Your decision" aside={<small className="count">{whenText(verdict.decided_at)}</small>}>
        <div className="decided" data-decision={verdict.decision}>
          <strong>{DECISION[verdict.decision]}</strong>
          <span>{work.nameOf(answer.key)}, {signed(answer.margin_m)}</span>
          {verdict.note !== '' ? <p>{verdict.note}</p> : null}
        </div>
        {changed ? (
          <Alert title="The answer has changed since">
            <p>{now === null ? `${work.nameOf(answer.key)} is not measured any more.` : `It is now ${signed(now.margin_m)} for ${work.nameOf(answer.key)}. You decided on ${signed(answer.margin_m)}.`} Decide again before you save a report.</p>
          </Alert>
        ) : null}
        {problem}
        <div className="actions">
          {changed ? null : <Button disabled={busy !== null || !settled} onClick={() => void run('report', () => onReport(answer.key))}>{busy === 'report' ? 'Making the report' : 'Save report (PDF)'}</Button>}
          <Button disabled={busy !== null || !settled} onClick={() => setEditing(true)}>{changed ? 'Decide again' : 'Change'}</Button>
          <Button kind="quiet" disabled={busy !== null} onClick={() => void say(() => undecide(id))}>Remove</Button>
        </div>
      </Section>
    );
  }
  const chosen = choice ?? verdict?.decision ?? null;
  return (
    <Section title="Your decision">
      <p className="note">On {work.nameOf(a.key)}. The app only measures the position: the conclusion is yours.</p>
      <div className="decide">
        <Segments label="Your decision" value={(chosen ?? '') as Decision} options={CHOICES} disabled={busy !== null || !settled} onChange={setChoice} />
        <textarea className="textarea" aria-label="Why" rows={2} maxLength={2000} placeholder="Why, if you want to say" value={note ?? verdict?.note ?? ''} onChange={(e) => setNote(e.target.value)} />
      </div>
      {problem}
      <div className="actions">
        <Button disabled={chosen === null || busy !== null || !settled} tip={chosen === null ? 'Choose one first' : undefined} onClick={() => chosen !== null && void say(() => decide(id, chosen, note ?? verdict?.note ?? '', a.key))}>Mark as decided</Button>
        {verdict !== null ? <Button kind="quiet" disabled={busy !== null} onClick={() => setEditing(false)}>Cancel</Button> : null}
      </div>
    </Section>
  );
}
