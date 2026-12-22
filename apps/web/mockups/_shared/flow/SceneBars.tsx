/** The bars that float over the 3D when it is the large picture. */
import type { ReactNode } from 'react';
import { VIEWS, type View } from '../data';
import type { Flow } from './use-flow';
import './scene-bars.css';

const ICONS: Readonly<Record<View, ReactNode>> = {
  camera: <><path d="M3 8h12v9H3zM15 11l6-3v9l-6-3" /></>,
  behind: <><circle cx="12" cy="7" r="2.500" /><path d="M8 20v-5a4 4 0 0 1 8 0v5M3 20h18" /></>,
  line: <><path d="M9 21 11.500 4h1L15 21M4 21h16" /></>,
  side: <><path d="M3 18h18M12 18V6M7 12h10M14.500 9.500 17 12l-2.500 2.500M9.500 9.500 7 12l2.500 2.500" /></>,
  top: <><path d="M4 5h16v14H4zM12 5v14" /><circle cx="12" cy="12" r="2.500" /></>,
};
export interface Display {
  readonly line: boolean;
  readonly distance: boolean;
  readonly grass: boolean;
}

export function SceneBars({ flow, display, onDisplay, children }: {
  readonly flow: Flow;
  readonly display: Display;
  readonly onDisplay: (d: Display) => void;
  readonly children?: ReactNode;
}) {
  const toggle = (key: keyof Display, label: string) => (
    <button type="button" aria-pressed={display[key]} onClick={() => onDisplay({ ...display, [key]: !display[key] })}>{label}</button>
  );
  return (
    <>
      <div className="sb sb-views" role="group" aria-label="3D view">
        {VIEWS.map((v) => (
          <button key={v.id} type="button" aria-pressed={v.id === flow.view} onClick={() => flow.setView(v.id)}>
            <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">{ICONS[v.id]}</svg>
            {v.name}
          </button>
        ))}
      </div>
      <div className="sb sb-display" role="group" aria-label="Show in the 3D">
        {flow.step === 'offside' ? <>{toggle('line', 'Offside line')}{toggle('distance', 'Distance')}</> : null}
        {toggle('grass', 'Grass')}
        {children}
      </div>
    </>
  );
}

export function ViewSelect({ flow }: { readonly flow: Flow }) {
  return (
    <select className="sb-select" aria-label="3D view" value={flow.view} onChange={(e) => flow.setView(e.target.value as View)}>
      {VIEWS.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
    </select>
  );
}
