/** Labelling by hand what the models are fitted on and scored against: touches of the ball, and body landmarks. */
import { useState } from 'react';
import { Segments } from '../ui/controls';
import { ContactLabels } from './labels/ContactLabels';
import { ExactFrames } from './labels/ExactFrames';
import { PoseLabels } from './labels/PoseLabels';

type Kind = 'exact' | 'contacts' | 'poses';

export function LabelsTab({ active }: { readonly active: boolean }) {
  const [kind, setKind] = useState<Kind>('exact');
  return (
    <div className="dev-page">
      <header><Segments label="What to label" value={kind} options={[['exact', 'Exact frame of a pass'], ['contacts', 'Touches of the ball'], ['poses', 'Body landmarks']]} onChange={setKind} /></header>
      <div hidden={kind !== 'exact'} style={{ minHeight: 0 }}><ExactFrames active={active && kind === 'exact'} /></div>
      {/* These stay, as either may hold something not saved yet. */}
      <div hidden={kind !== 'contacts'} style={{ minHeight: 0 }}><ContactLabels active={active && kind === 'contacts'} /></div>
      <div hidden={kind !== 'poses'} style={{ minHeight: 0 }}><PoseLabels active={active && kind === 'poses'} /></div>
    </div>
  );
}
