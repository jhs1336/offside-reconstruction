/**
 * Places in the app where the developer tools can add something of their own.
 * Each is empty, and draws nothing, unless the tools are open (`Dock.tsx`
 * fills them); a build made without the tools' key has none.
 */
import { useSyncExternalStore, type ComponentType } from 'react';
import type { FinalScene } from '../../world/scene-api';
import type { Work } from '../incident/work';
import type { Moment } from '../moment/use-moment';

export interface SlotProps {
  /** Beside the open incident; `work` null: its moment is still being chosen. */
  readonly incident: { readonly work: Work | null; readonly moment: Moment };
  /** Over the incident's frame, in its pixels; `u` is one screen pixel in them. */
  readonly footage: { readonly work: Work; readonly u: number };
  /** Over whichever frame of the video the Moment step shows. */
  readonly moment: { readonly moment: Moment; readonly u: number };
  /** In the 3D scene. */
  readonly world: { readonly scene: FinalScene };
  /** Over the 3D's picture. */
  readonly overWorld: { readonly scene: FinalScene };
}
type Filled = { readonly [K in keyof SlotProps]?: ComponentType<SlotProps[K]> };

let filled: Filled = {};
const watching = new Set<() => void>();
const watch = (changed: () => void) => {
  watching.add(changed);
  return () => void watching.delete(changed);
};
function set(to: Filled): void {
  filled = to;
  for (const changed of watching) changed();
}

/** Fill them all; gives what empties them again. */
export function fillSlots(to: Filled): () => void {
  set(to);
  return () => set({});
}

export function DevSlot<K extends keyof SlotProps>({ name, ...props }: { readonly name: K } & SlotProps[K]) {
  const Inside = useSyncExternalStore(watch, () => filled[name]) as ComponentType<object> | undefined;
  return Inside ? <Inside {...props} /> : null;
}
