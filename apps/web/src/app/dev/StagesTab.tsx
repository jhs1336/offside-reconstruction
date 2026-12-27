/** How far each part of the incident has got and why, and what can be done with it and with the incident as a whole. */
import { getPipeline } from '../incident/plan';
import { getQuality, qualityOf } from '../incident/quality';
import type { Work } from '../incident/work';
import { go, STEP_IDS } from '../route';
import { Button } from '../ui/controls';
import { archiveUrl, copyIncident, JOB_LABEL, listFiles, listJobs, removeFiles, removeIncident } from './dev-api';
import { reloadApp } from './door';
import { when } from './format';
import { FOLLOWED_BY_APP, STAGE } from './stages';
import { Problem, Table } from './ui';
import { useAct, useRead } from './use-read';

const STATE: Readonly<Record<string, string>> = { done: 'dev-good', failed: 'dev-bad' };

export function StagesTab({ work, active }: { readonly work: Work; readonly active: boolean }) {
  const { id } = work;
  // Read again whenever the app's own plan changes.
  const version = `${JSON.stringify(work.plan?.stages.map((s) => [s.state, s.made_at]))} ${work.job?.id}`;
  const plan = useRead(active ? id : null, (signal) => getPipeline(id, signal), undefined, version);
  const about = work.attacker?.key ?? null;
  const quality = useRead(active ? `${id} ${about}` : null, (signal) => getQuality(id, about, signal), undefined, version);
  const files = useRead(active ? id : null, (signal) => listFiles(id, signal), undefined, version);
  const jobs = useRead(active ? id : null, listJobs, 1500);
  const { busy, error, act } = useAct();
  const mine = (jobs.data ?? []).filter((j) => j.id === id && j.state !== 'done');
  const following = mine.some((j) => j.state === 'running');
  const held = busy !== null || following || work.job !== null;
  const saved = (stage: string) => (files.data ?? []).filter((f) => f.stage === stage && f.removable).map((f) => f.name);
  /** `read`: the app does not know of it, so it reads everything again. */
  const change = async (name: string, does: () => Promise<unknown>, read: boolean) => {
    const done = await act(name, does);
    if (done && read) reloadApp();
    else {
      plan.again();
      files.again();
    }
  };
  return (
    <div className="dev-page">
      <header>
        <span><code>{id}</code></span>
        <Button disabled={busy !== null} onClick={() => void act('copy', async () => go({ screen: 'incident', id: (await copyIncident(id)).id, step: null }))}>Copy incident</Button>
        <a className="button" href={archiveUrl(id)} download>Download as zip</a>
        <Button disabled={held} tip="It can be put back from Trash" onClick={() => void act('trash', async () => {
          await removeIncident(id);
          go({ screen: 'library' });
        })}>Move to trash</Button>
      </header>
      <div className="dev-column section">
        <Problem text={error ?? plan.error ?? files.error} />
        {mine.map((j) => <p key={j.kind} className="note" role="status">{JOB_LABEL[j.kind]}: {j.state === 'running' ? `${j.stage ?? 'running'}, ${j.done} of ${j.total}` : j.error}</p>)}
        <Table label="Stages" rows={plan.data?.stages ?? []} keyOf={(s) => s.id} none="Reading." columns={[
          { head: 'Stage', cell: (s) => <button type="button" className="link" onClick={() => work.goTo(STEP_IDS.indexOf(STAGE[s.id].step))}>{STAGE[s.id].label}</button> },
          { head: 'State', cell: (s) => <span className={STATE[s.state]}>{s.state === 'done' || s.state === 'failed' ? s.state : <em>{s.state}</em>}</span> },
          { head: 'Score', right: true, cell: (s) => qualityOf(quality.data, s.id)?.score ?? '' },
          { head: 'Weakest in', long: true, cell: (s) => qualityOf(quality.data, s.id)?.factors.slice(0, 3).map((f) => `${f.text} (${f.score.toFixed(2)}, ${f.basis})`).join('; ') ?? '' },
          { head: 'Made', cell: (s) => (s.made_at === null ? '' : when(s.made_at)) },
          { head: 'Why', long: true, cell: (s) => [s.reason, s.needs.length > 0 ? `Needs ${s.needs.map((n) => STAGE[n].label.toLowerCase()).join(', ')}.` : null].filter(Boolean).join(' ') },
          { head: 'Models', long: true, cell: (s) => <>{s.models_state === 'current' || !s.models_state ? null : <em>{s.models_state}: </em>}{(s.models ?? []).map((m) => [m.weights.split('/').at(-1), m.version?.slice(0, 8)].filter(Boolean).join(' ') || `${m.part} not recorded`).join(', ')}</> },
          {
            head: '', right: true, cell: (s) => {
              const { make } = STAGE[s.id];
              const names = saved(s.id);
              return (
                <span className="actions">
                  {make !== null ? <Button disabled={held || s.needs.length > 0} onClick={() => void change(s.id, () => make(work), !FOLLOWED_BY_APP.has(s.id))}>{busy === s.id ? 'Making' : s.state === 'missing' ? 'Make' : 'Make again'}</Button> : null}
                  {names.length > 0 ? <Button disabled={held} tip={`To the trash: ${names.join(', ')}`} onClick={() => void change(`remove ${s.id}`, () => removeFiles(id, names), true)}>Remove</Button> : null}
                </span>
              );
            },
          },
        ]} />
        {quality.data ? <p className="note">{quality.data.verdict}, {quality.data.score ?? 'no score'}{quality.data.reasons.length > 0 ? `: ${quality.data.reasons.map((r) => `${r.stage} ${r.code}`).join(', ')}` : ''}. Exact {quality.data.exact ?? 'none'}, sound {quality.data.sound ?? 'none'}. Lost to: {(quality.data.losses ?? []).map((x) => `${x.stage} ${x.code} ${Math.round(100 * x.share)}%`).join(', ') || 'nothing'}.</p> : null}
        {plan.data?.suggested_moment ? <p className="note">The nearest touch found is at frame {plan.data.suggested_moment.frame_index} ({plan.data.suggested_moment.offset > 0 ? '+' : ''}{plan.data.suggested_moment.offset}).</p> : null}
        <p className="note">An unfinished incident makes what is missing by itself, so a part removed from one comes back.</p>
      </div>
    </div>
  );
}
