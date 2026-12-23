/**
 * The developer tools: a panel along the bottom of the app, or over all of
 * it. Its first tabs are about the incident that is open, and are drawn from
 * inside the app's own screen (`IncidentTools`), so that they follow it and
 * change it live; the others are about the app as a whole.
 */
import { useCallback, useEffect, useMemo, useState, type PointerEvent, type ReactNode } from 'react';
import { go, parseRoute, useHash } from '../route';
import { IconButton, Menu, MenuItem, Tips } from '../ui/controls';
import { ApiTab } from './ApiTab';
import { BackendTab } from './BackendTab';
import { BrowserTab } from './BrowserTab';
import './dev.css';
import { endSession } from './dev-api';
import { closeDoor } from './door';
import { FrameLayers } from './FrameLayers';
import { IncidentsTab } from './IncidentsTab';
import { IncidentTools } from './IncidentTools';
import { LabelsTab } from './LabelsTab';
import { LogTab } from './LogTab';
import { MomentLayers } from './MomentLayers';
import { fillSlots } from './slots';
import { APP_TABS, getDev, INCIDENT_TABS, isIncidentTab, openTab, setDev, useDev, type AppTab, type TabId } from './store';
import { TrashTab } from './TrashTab';
import { VideosTab } from './VideosTab';
import { VideoOver, WorldLayers } from './WorldLayers';

const LEAST = 120;
/** What stays of the app over the panel. */
const ROOM = 180;
const fits = (height: number) => Math.round(Math.max(LEAST, Math.min(window.innerHeight - ROOM, height)));

function Grip({ height }: { readonly height: number }) {
  const press = (e: PointerEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    const from = e.clientY;
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    el.onpointermove = (to) => setDev({ height: fits(height + from - to.clientY), folded: false });
    el.onpointerup = el.onpointercancel = () => { el.onpointermove = el.onpointerup = el.onpointercancel = null; };
  };
  return (
    <div className="dev__grip" role="separator" aria-orientation="horizontal" aria-label="Height of the panel" aria-valuenow={height} tabIndex={0} onPointerDown={press}
      onKeyDown={(e) => { if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); e.stopPropagation(); setDev({ height: fits(height + (e.key === 'ArrowUp' ? 24 : -24)) }); } }} />
  );
}

export default function Dock() {
  const hash = useHash();
  const route = useMemo(() => parseRoute(hash), [hash]);
  const chosen = useDev((s) => s.tab);
  const height = useDev((s) => s.height);
  const folded = useDev((s) => s.folded);
  const full = useDev((s) => s.full);
  /** The moment is being chosen, for an incident that is not there yet: only what is about that. */
  const choosing = route.screen === 'new' && route.video !== null;
  const has = (tab: TabId) => !isIncidentTab(tab) || route.screen === 'incident' || (choosing && (tab === 'step' || tab === 'layers'));
  const tab: TabId = has(chosen) ? chosen : 'incidents';
  const whole = full[tab] === true && !folded;
  useEffect(() => fillSlots({ incident: IncidentTools, footage: FrameLayers, moment: MomentLayers, world: WorldLayers, overWorld: VideoOver }), []);
  const host = useCallback((el: HTMLElement | null) => setDev({ host: el }), []);

  // A tab is made the first time it is opened and then kept, so that nothing done in it is lost.
  const [seen, setSeen] = useState<ReadonlySet<TabId>>(new Set([tab]));
  if (!seen.has(tab)) setSeen(new Set([...seen, tab]));
  const active = (t: AppTab) => t === tab && !folded;
  const open = (id: string) => go({ screen: 'incident', id, step: null });
  const draw: Readonly<Record<AppTab, () => ReactNode>> = {
    incidents: () => <IncidentsTab active={active('incidents')} current={route.screen === 'incident' ? route.id : null} />,
    videos: () => <VideosTab active={active('videos')} onIncident={open} />,
    labels: () => <LabelsTab active={active('labels')} />,
    backend: () => <BackendTab active={active('backend')} />,
    log: () => <LogTab active={active('log')} />,
    api: () => <ApiTab active={active('api')} />,
    browser: () => <BrowserTab active={active('browser')} />,
    trash: () => <TrashTab active={active('trash')} />,
  };
  const button = ([id, name]: readonly [TabId, string]) => (
    <button key={id} type="button" role="tab" aria-selected={id === tab} disabled={!has(id)} data-tip={has(id) ? undefined : 'Open an incident first'}
      onClick={() => (id === getDev().tab && !folded && !whole ? setDev({ folded: true }) : openTab(id))}>{name}</button>
  );
  return (
    <section className="dev" aria-label="Developer tools" data-full={whole || undefined} data-folded={folded || undefined} style={folded ? undefined : { height: fits(height) }}>
      {whole || folded ? null : <Grip height={height} />}
      <header className="dev__head">
        <div className="dev__tabs" role="tablist" aria-label="Developer tools">{INCIDENT_TABS.map(button)}<hr />{APP_TABS.map(button)}</div>
        <IconButton icon={whole ? 'dock' : 'popout'} label={whole ? 'Back under the app' : 'Fill the window'} onClick={() => setDev({ folded: false, full: { ...full, [tab]: !whole } })} />
        <IconButton icon={folded ? 'plus' : 'minus'} label={folded ? 'Unfold' : 'Only show the tabs'} onClick={() => setDev({ folded: !folded })} />
        <Menu label="Lock or close" side="below" button="…">
          <MenuItem onClick={() => closeDoor()}>Close (Ctrl Alt Shift D)</MenuItem>
          <MenuItem onClick={() => void endSession().finally(() => closeDoor(true))}>Lock: ask for the key again</MenuItem>
        </Menu>
      </header>
      <div className="dev__body" hidden={folded}>
        <div ref={host} hidden={!isIncidentTab(tab)} />
        {[...seen].map((t) => (isIncidentTab(t) ? null : <div key={t} className="dev__tab" role="tabpanel" hidden={t !== tab}>{draw[t]()}</div>))}
      </div>
      {route.screen === 'library' ? <Tips /> : null}
    </section>
  );
}
