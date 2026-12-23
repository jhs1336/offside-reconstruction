/** Every file the incident has on disk. */
import type { StageId } from '../incident/plan';
import type { Work } from '../incident/work';
import { Button, Section } from '../ui/controls';
import { fileUrl, listFiles, removeFiles, saveFile, type StoredFile } from './dev-api';
import { reloadApp } from './door';
import { FileView } from './FileView';
import { bytes, when } from './format';
import { STAGE } from './stages';
import { setDev, useDev } from './store';
import { Column, Columns, Problem, Table } from './ui';
import { useAct, useRead } from './use-read';

export function FilesTab({ work, active }: { readonly work: Work; readonly active: boolean }) {
  const { id } = work;
  const files = useRead(active ? id : null, (signal) => listFiles(id, signal), undefined, `${JSON.stringify(work.plan?.stages.map((s) => s.made_at))} ${work.job?.id}`);
  const openName = useDev((s) => s.file);
  const { busy, error, act } = useAct();
  const all = files.data ?? [];
  const open = all.find((f) => f.name === openName) ?? null;
  // The app reads what was changed, as if it had made it itself.
  const change = async (f: StoredFile) => {
    if (await act(f.name, () => removeFiles(id, [f.name]))) reloadApp();
  };
  return (
    <Columns>
      <Column wide={2}>
        <Section title="Files" aside={<span className="count">{all.length > 0 ? `${all.length}, ${bytes(all.reduce((sum, f) => sum + f.size_bytes, 0))}` : null}</span>}>
          <Problem text={error ?? files.error} />
          <Table label="Files" rows={all} keyOf={(f) => f.name} current={openName} onPick={(f) => setDev({ file: f.name })} none="Reading." columns={[
            { head: 'File', cell: (f) => f.name },
            { head: 'What it is', long: true, cell: (f) => f.label ?? 'Not known to this version' },
            { head: 'Stage', cell: (f) => (f.stage === null ? '' : (STAGE[f.stage as StageId]?.label ?? f.stage)) },
            { head: 'Size', right: true, cell: (f) => bytes(f.size_bytes) },
            { head: 'Changed', cell: (f) => when(f.modified_at) },
            { head: '', right: true, cell: (f) => (f.removable ? <span className="actions" onClick={(e) => e.stopPropagation()}><Button disabled={busy !== null} tip="It can be put back from Trash" onClick={() => void change(f)}>Move to trash</Button></span> : null) },
          ]} />
        </Section>
      </Column>
      <Column wide={2}>
        {open !== null ? (
          <FileView url={fileUrl(id, open.name)} name={open.name} version={open.modified_at}
            onSave={open.editable ? (text) => saveFile(id, open.name, text).then(reloadApp) : null} />
        ) : <Section><p className="note">Pick a file to look inside it.</p></Section>}
      </Column>
    </Columns>
  );
}
