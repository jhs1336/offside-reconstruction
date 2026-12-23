/** The tabs about the incident that is open. They are drawn from inside its screen, into the panel, so that they have all it has. */
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { FilesTab } from './FilesTab';
import { LayersTab } from './LayersTab';
import type { SlotProps } from './slots';
import { StagesTab } from './StagesTab';
import { MomentStep } from './steps/MomentStep';
import { PitchStep } from './steps/PitchStep';
import { PlayersStep } from './steps/PlayersStep';
import { TeamsStep } from './steps/TeamsStep';
import { BodiesStep } from './steps/BodiesStep';
import { OffsideStep } from './steps/OffsideStep';
import { isIncidentTab, useDev, type IncidentTab } from './store';
import { TracksTab } from './TracksTab';
import { Json } from './ui';
import { useSaved, type SavedReads } from './use-saved';
import type { Work } from '../incident/work';
import type { Moment } from '../moment/use-moment';

export interface StepProps {
  readonly work: Work;
  readonly reads: SavedReads;
}
function Step({ work, moment, reads }: { readonly work: Work | null; readonly moment: Moment; readonly reads: SavedReads }) {
  if (work === null || work.step.id === 'moment') return <MomentStep work={work} moment={moment} />;
  const props = { work, reads };
  switch (work.step.id) {
    case 'pitch': return <PitchStep {...props} />;
    case 'players': return <PlayersStep {...props} />;
    case 'teams': return <TeamsStep {...props} />;
    case 'bodies': return <BodiesStep {...props} />;
    case 'offside': return <OffsideStep {...props} />;
  }
}

export function IncidentTools({ work, moment }: SlotProps['incident']) {
  const host = useDev((s) => s.host);
  const tab = useDev((s) => s.tab);
  const folded = useDev((s) => s.folded);
  const reads = useSaved(work);
  // The video over the 3D holds it at the recording camera: afterwards it goes back to the view that is open.
  const comparing = useDev((s) => s.layers.compare === true);
  const latest = useRef(work);
  useEffect(() => {
    latest.current = work;
  });
  useEffect(() => {
    if (!comparing) return;
    return () => latest.current?.setView(latest.current.view.id);
  }, [comparing]);
  // Kept once it was opened, as something may be half done in it.
  const [seen, setSeen] = useState<ReadonlySet<IncidentTab>>(new Set());
  if (isIncidentTab(tab) && !seen.has(tab)) setSeen(new Set([...seen, tab]));
  if (host === null || folded) return null;
  const draw = (t: IncidentTab) => {
    if (t === 'step') return <Step work={work} moment={moment} reads={reads} />;
    if (t === 'layers') return <LayersTab work={work} moment={moment} />;
    if (work === null) return null;
    switch (t) {
      case 'tracks': return <TracksTab work={work} moment={moment} reads={reads} />;
      case 'stages': return <StagesTab work={work} active={t === tab} />;
      case 'files': return <FilesTab work={work} active={t === tab} />;
      // Everything the app's own screen holds now. It is only drawn while it is looked at.
      case 'state': return t === tab ? <div className="dev-column section"><Json name="work" value={work} /></div> : null;
    }
  };
  return createPortal([...seen].map((t) => <div key={t} className="dev__tab" role="tabpanel" hidden={t !== tab}>{draw(t)}</div>), host);
}
