/** Keys for a labelling tool: they come before the app's own, which mean something else on the screen behind it. */
import { useEffect, useRef } from 'react';
import { isTyping } from '../../../video/keys';

/** `act` says whether the key was its own. */
export function useKeys(active: boolean, act: (event: KeyboardEvent) => boolean): void {
  const latest = useRef(act);
  useEffect(() => {
    latest.current = act;
  });
  useEffect(() => {
    if (!active) return;
    const key = (event: KeyboardEvent) => {
      if (isTyping(event.target) || !latest.current(event)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
    };
    window.addEventListener('keydown', key, true);
    return () => window.removeEventListener('keydown', key, true);
  }, [active]);
}
