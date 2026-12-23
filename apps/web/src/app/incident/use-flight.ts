/**
 * When to fly from the footage into the 3D: by itself the first time an
 * incident's bodies are there, and the first time its offside line is; and
 * whenever it is asked for.
 */
import { useCallback, useEffect, useState } from 'react';
import type { StepId } from '../route';
import type { FlightKind } from './flight-path';

/** Not started after this long (ms), it is left out: nobody waits for it. */
const TOO_LONG = 12_000;
const kindOf = (step: StepId): FlightKind | null => (step === 'bodies' || step === 'offside' ? step : null);
const still = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

export function useFlight({ step, due, ready, flown }: {
  readonly step: StepId;
  /** The flights this incident still has to come. */
  readonly due: readonly FlightKind[];
  /** Everything it shows is there. */
  readonly ready: boolean;
  /** It has been seen (or left out), and does not come by itself again. */
  readonly flown: (kind: FlightKind) => void;
}) {
  const [flight, setFlight] = useState<{ readonly kind: FlightKind; readonly going: boolean } | null>(null);
  const kind = kindOf(step);
  if (flight !== null && flight.kind !== kind) setFlight(null);
  const waiting = kind !== null && due.includes(kind) && !still();
  const first = waiting && flight === null && ready;
  useEffect(() => {
    if (first && kind !== null) setFlight({ kind, going: false });
  }, [first, kind]);
  // Seen as soon as it starts: leaving halfway does not bring it back.
  const going = flight?.going === true;
  useEffect(() => {
    if (going && kind !== null) flown(kind);
  }, [going, kind, flown]);
  const pending = flight !== null && !going;
  useEffect(() => {
    if (!pending || kind === null) return;
    const timer = setTimeout(() => {
      setFlight(null);
      flown(kind);
    }, TOO_LONG);
    return () => clearTimeout(timer);
  }, [pending, kind, flown]);
  return {
    flight,
    /** It is about to come: the 3D it leads into is not shown before it. */
    awaited: waiting && !going,
    /** Ready to be asked for. */
    canFly: kind !== null && ready && flight === null,
    fly: useCallback(() => {
      if (kind !== null) setFlight({ kind, going: false });
    }, [kind]),
    takeOff: useCallback(() => setFlight((f) => (f === null ? null : { ...f, going: true })), []),
    land: useCallback(() => setFlight(null), []),
  };
}
