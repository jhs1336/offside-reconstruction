/** Everything removed or replaced from here, to put back or delete. */
import { Button } from '../ui/controls';
import { deleteForGood, listTrash, restore } from './dev-api';
import { reloadApp } from './door';
import { bytes, when } from './format';
import { Problem, Table } from './ui';
import { useAct, useRead } from './use-read';

export function TrashTab({ active }: { readonly active: boolean }) {
  const trash = useRead(active ? 'trash' : null, listTrash);
  const { busy, error, act } = useAct();
  const all = trash.data ?? [];
  const change = (does: () => Promise<unknown>, back = false) => void act('trash', does).then((done) => {
    trash.again();
    if (done && back) reloadApp();
  });
  const total = all.reduce((sum, e) => sum + e.size_bytes, 0);
  return (
    <div className="dev-page">
      <header>
        <span>{all.length === 0 ? '' : `${all.length}, ${bytes(total)}`}</span>
        <Button disabled={all.length === 0 || busy !== null} onClick={() => {
          if (window.confirm(`Delete everything in the trash (${bytes(total)}) for good?`)) change(async () => { for (const e of all) await deleteForGood(e.id); });
        }}>Empty the trash</Button>
      </header>
      <div className="dev-column section">
        <Problem text={error ?? trash.error} />
        <Table label="Trash" rows={all} keyOf={(e) => e.id} none={trash.data === null ? 'Reading.' : 'The trash is empty.'} columns={[
          { head: 'What', long: true, cell: (e) => (e.kind === 'incident' ? 'The whole incident' : e.names.join(', ')) },
          { head: 'Incident', cell: (e) => <>{e.title} <small>{e.incident_id.slice(4, 12)}</small></> },
          { head: 'Size', right: true, cell: (e) => bytes(e.size_bytes) },
          { head: 'Removed', cell: (e) => when(e.at) },
          {
            head: '', right: true, cell: (e) => (
              <span className="actions">
                <Button disabled={busy !== null} onClick={() => change(() => restore(e.id), true)}>Put back</Button>
                <Button disabled={busy !== null} onClick={() => { if (window.confirm('Delete this for good?')) change(() => deleteForGood(e.id)); }}>Delete for good</Button>
              </span>
            ),
          },
        ]} />
      </div>
    </div>
  );
}
