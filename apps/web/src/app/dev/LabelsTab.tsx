/** Labelling by hand what the models are fitted on and scored against: touches of the ball, and body landmarks. */
import { useState } from 'react';
import { Segments } from '../ui/controls';
import { ContactLabels } from './labels/ContactLabels';
import { PoseLabels } from './labels/PoseLabels';

type Kind = 'contacts' | 'poses';

export function LabelsTab({ active }: { readonly active: boolean }) {
  const [kind, setKind] = useState<Kind>('contacts');
  return (
    <div className="dev-page">
      <header><Segments label="What to label" value={kind} options={[['contacts', 'Touches of the ball'], ['poses', 'Body landmarks']]} onChange={setKind} /></header>
      {/* Both stay, as either may hold something not saved yet. */}
      <div hidden={kind !== 'contacts'} style={{ minHeight: 0 }}><ContactLabels active={active && kind === 'contacts'} /></div>
      <div hidden={kind !== 'poses'} style={{ minHeight: 0 }}><PoseLabels active={active && kind === 'poses'} /></div>
    </div>
  );
}
