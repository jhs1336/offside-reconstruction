/** One incident in a list: its picture, what it is called and how far it has got. */
import { useState } from 'react';
import { DECISION, videoName } from '../format';
import { Button, Menu, MenuItem } from '../ui/controls';
import { Icon } from '../ui/Icon';
import { STEPS } from '../incident/steps';
import { STATE } from './done';

export function Card({ name: own, time, file, note, decision, done, older = false, picture, warning, onOpen, onRename, onDelete }: {
  /** What the user called it; else it goes by its time in the video. */
  readonly name: string | null;
  readonly time: string;
  readonly file: string;
  readonly note: string;
  readonly decision: keyof typeof DECISION | null;
  /** How many of the steps have a saved result. */
  readonly done: number;
  /** Something in it was made by a model that has been replaced since. */
  readonly older?: boolean;
  /** The address of its picture. */
  readonly picture: string;
  /** What deleting it means. */
  readonly warning?: string;
  readonly onOpen: () => void;
  /** Neither: it is not the user's to change. */
  readonly onRename?: (name: string) => void;
  readonly onDelete?: () => void;
}) {
  const [asking, setAsking] = useState<'name' | 'delete' | null>(null);
  const [name, setName] = useState('');
  const called = own ?? `${videoName(file)}, ${time}`;
  return (
    <>
      <button type="button" className="card" onClick={onOpen}>
        <img src={picture} alt="" loading="lazy" decoding="async" />
        <span className="card__text">
          <strong>{own ?? time}</strong>
          <small data-decision={decision ?? undefined}>{decision ? `Decided: ${DECISION[decision]}` : STATE[done]}</small>
          {own ? <span>{time}{note ? `, ${note}` : ''}</span> : note ? <span>{note}</span> : null}
          {older ? <span>Made with older models</span> : null}
        </span>
        <span className="card__steps" aria-hidden="true">{STEPS.map((s, n) => <i key={s.id} data-done={n < done || undefined} />)}</span>
      </button>
      {onRename && onDelete ? (
        <div className="card__menu">
          <Menu label={`Change ${called}`} side="below" button={<Icon name="down" />}>
            <MenuItem onClick={() => { setName(own ?? ''); setAsking('name'); }}>Rename</MenuItem>
            <MenuItem onClick={() => setAsking('delete')}>Delete</MenuItem>
          </Menu>
        </div>
      ) : null}
      {asking === 'name' ? (
        <form className="card__ask" onSubmit={(e) => { e.preventDefault(); setAsking(null); onRename?.(name); }}>
          <input className="field" aria-label="Name of the project" autoFocus maxLength={200} spellCheck={false} placeholder={time} value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape') setAsking(null); }} />
          <div className="actions"><Button type="submit" kind="main">Rename</Button><Button kind="quiet" onClick={() => setAsking(null)}>Cancel</Button></div>
        </form>
      ) : asking === 'delete' ? (
        <div className="card__ask" role="alertdialog" aria-label={`Delete ${called}`}>
          <p>Delete {called}? {warning}</p>
          <div className="actions"><Button kind="main" onClick={() => { setAsking(null); onDelete?.(); }}>Delete</Button><Button kind="quiet" onClick={() => setAsking(null)}>Keep it</Button></div>
        </div>
      ) : null}
    </>
  );
}
