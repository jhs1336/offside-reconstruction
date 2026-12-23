/** What the backend is, holds and is doing. */
import { getAutomaticStatus } from '../../calibration/calibration-api';
import { getBodyModels } from '../../bodies/bodies-api';
import { getDetectionStatus } from '../../detection/detection-api';
import { getPoseModels } from '../../pose/pose-api';
import { Button, Facts, Section } from '../ui/controls';
import { getBackend, JOB_LABEL, listJobs, releaseModels } from './dev-api';
import { bytes, when, words } from './format';
import { Column, Columns, Problem, Table } from './ui';
import { useAct, useRead } from './use-read';

/** What is installed, as the app's own routes say. */
async function installed(signal: AbortSignal): Promise<readonly (readonly [string, string])[]> {
  const [detection, calibration, pose, bodies] = await Promise.all([getDetectionStatus(signal), getAutomaticStatus(signal), getPoseModels(signal), getBodyModels(signal)]);
  const say = (ok: boolean, why: string | null | undefined) => (ok ? 'installed' : (why ?? 'not installed'));
  return [
    ['People and ball', say(detection.available, detection.message)],
    [`Pitch, ${calibration.model}`, say(calibration.available, calibration.message)],
    ...pose.map((p) => [`Landmarks, ${p.name}${p.default ? ' (default)' : ''}`, `${say(p.installed, null)}${p.missing.length > 0 ? `, has no ${p.missing.map(words).join(', ')}` : ''}`] as const),
    ...bodies.map((b) => [`Bodies, ${b.name} (${b.approach})`, say(b.available && b.installed, b.reason)] as const),
  ];
}

export function BackendTab({ active }: { readonly active: boolean }) {
  const backend = useRead(active ? 'backend' : null, getBackend, 5000);
  const jobs = useRead(active ? 'jobs' : null, listJobs, 1500);
  const models = useRead(active ? 'models' : null, installed);
  const { busy, error, act } = useAct();
  const b = backend.data;
  return (
    <Columns>
      <Column wide={2}>
        <Section title="Jobs since it started">
          <Table label="Jobs" rows={jobs.data ?? []} keyOf={(j) => `${j.kind} ${j.id}`} columns={[
            { head: 'Job', cell: (j) => JOB_LABEL[j.kind] },
            { head: 'For', cell: (j) => <code>{j.id.slice(0, 16)}</code> },
            { head: 'State', cell: (j) => (j.state === 'running' ? <em>{j.state}</em> : j.state) },
            { head: 'How far', right: true, cell: (j) => `${j.stage ? `${words(j.stage)} ` : ''}${j.done} of ${j.total}` },
            { head: 'Error', long: true, cell: (j) => j.error },
          ]} />
          <Problem text={error ?? backend.error ?? jobs.error} />
        </Section>
      </Column>
      {b !== null ? (
        <>
          <Column>
            <Section title="Models in memory">
              {b.reconstructing ? <p className="note">Bodies are being made now.</p> : null}
              {b.loaded.length > 0 ? <ul>{b.loaded.map((l) => <li key={l}>{l}</li>)}</ul> : <p className="note">None.</p>}
              <div className="actions"><Button disabled={busy !== null || b.loaded.length === 0} onClick={() => void act('release', releaseModels).then(backend.again)}>Release what is idle</Button></div>
            </Section>
            <Section title="System">
              <Facts rows={[
                ['Started', when(b.started_at)], ['Python', `${b.python}, ${b.platform}`], ['PyTorch', b.torch ?? 'not loaded yet'], ['GPU', b.gpu === null ? 'none in use' : `${b.gpu.name} (${b.gpu.device})`],
                b.gpu ? ['Its memory', `${bytes(b.gpu.allocated_bytes)} in use, ${bytes(b.gpu.reserved_bytes)} held of ${bytes(b.gpu.total_bytes)}`] : null, ['Disk', `${bytes(b.disk_free_bytes)} free`],
              ]} />
            </Section>
          </Column>
          <Column>
            <Section title="Settings"><Facts rows={b.settings.map((s) => [s.name, <span key={s.name}>{s.value}{s.given ? '' : <small> (default)</small>}</span>] as const)} /></Section>
            <Section title="Saved data"><Facts rows={b.storage.map((s) => [s.label, <span key={s.label} data-tip={s.path}>{s.items}, {bytes(s.size_bytes)}</span>] as const)} /></Section>
          </Column>
        </>
      ) : null}
      <Column><Section title="Installed"><Problem text={models.error} /><Facts rows={models.data ?? []} /></Section></Column>
    </Columns>
  );
}
