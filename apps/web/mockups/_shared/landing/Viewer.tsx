/**
 * The app's own 3D (`src/app/incident/World`), set in a page: the page still
 * scrolls over it, and it is only drawn once it is near the screen.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { FlightKind, Rect } from '../../../src/app/incident/flight-path';
import type { Flying } from '../../../src/app/incident/FlyRig';
import { photoOf, type Photo } from '../../../src/app/incident/photo';
import { useSilhouettes } from '../../../src/app/incident/silhouettes';
import type { View } from '../../../src/app/incident/views';
import { World, type WorldDisplay, type WorldLook } from '../../../src/app/incident/World';
import type { Teams } from '../../../src/app/people';
import type { AttackerMargin } from '../../../src/offside/offside-api';
import { useBodies, type Call } from './calls';
import './viewer.css';

export const DISPLAY: WorldDisplay = { plane: true, distance: true, numbers: true, grass: true, lineColour: '#ffb224', unsure: false, kit: true };
const NOTHING = () => undefined;
const NOBODY: readonly AttackerMargin[] = [];

/** On screen, or about to be. Once it has been, it stays drawn. */
export function useNear<T extends Element>(margin = '400px') {
  const ref = useRef<T>(null);
  const [near, setNear] = useState(false);
  useEffect(() => {
    if (near || ref.current === null) return;
    const seen = new IntersectionObserver(([e]) => { if (e.isIntersecting) setNear(true); }, { rootMargin: margin });
    seen.observe(ref.current);
    return () => seen.disconnect();
  }, [near, margin]);
  return [ref, near] as const;
}

export interface FlightProps {
  readonly kind: FlightKind;
  /** Off it goes. Until then the frame lies there as the photograph it is. */
  readonly going: boolean;
  /** Where the frame lies on the canvas (default: all of it, as large as it goes). */
  readonly from?: () => Rect | null;
  /** The 3D wears the photograph now: a page that showed its own (`from`) can take it away. */
  readonly onReady?: () => void;
  readonly onEnd: () => void;
}

export function Viewer({ call, view, turn, attacker, all = false, line = true, current, hover = null, teams, display, look, shift, flight = null, onPick, onHover, loading }: {
  readonly call: Call | null;
  readonly view: View;
  readonly turn?: number;
  /** Whose distance is drawn (null: nobody's). */
  readonly attacker: string | null;
  /** Everyone else's distances too, more quietly. */
  readonly all?: boolean;
  readonly line?: boolean;
  readonly current?: string | null;
  readonly hover?: string | null;
  readonly teams?: Teams | null;
  readonly display?: Partial<WorldDisplay>;
  readonly look?: WorldLook;
  readonly shift?: readonly [number, number];
  readonly flight?: FlightProps | null;
  readonly onPick?: (key: string) => void;
  readonly onHover?: (key: string | null) => void;
  /** Shown until the 3D is there. */
  readonly loading?: ReactNode;
}) {
  const [root, near] = useNear<HTMLDivElement>();
  const bodies = useBodies(call?.id ?? 'beyond', near && call !== null);
  const shown = useMemo(() => ({ ...DISPLAY, ...display }), [display]);
  const a = call?.attackers.find((m) => m.key === attacker) ?? null;
  const others = useMemo(() => (all && call !== null ? call.attackers.filter((m) => m.key !== attacker && m.margin_m > -6) : NOBODY), [all, call, attacker]);

  // The wheel belongs to the page. With Ctrl (a pinch on a trackpad) it zooms.
  useEffect(() => {
    const el = root.current;
    if (el === null) return;
    const wheel = (e: WheelEvent) => { if (!e.ctrlKey) e.stopPropagation(); };
    el.addEventListener('wheel', wheel, { capture: true, passive: true });
    return () => el.removeEventListener('wheel', wheel, { capture: true });
  }, [root]);

  // --- the flight out of the photograph ---------------------------------------------
  const flies = flight !== null;
  /** Left halfway, a flight leaves the plane half drawn: the 3D then starts afresh. */
  const [flown, setFlown] = useState<'no' | 'flying' | 'landed' | 'skipped'>('no');
  if (flies && flown !== 'flying' && flown !== 'landed') setFlown('flying');
  if (!flies && flown === 'flying') setFlown('skipped');
  const silhouettes = useSilhouettes(call?.scene.world.camera ?? null, flies ? (bodies?.placed ?? null) : null, null);
  const outlines = silhouettes?.bodies ?? null;
  const [photo, setPhoto] = useState<{ readonly id: string; readonly photo: Photo } | null>(null);
  useEffect(() => {
    if (!flies || call === null || outlines === null) return;
    let on = true;
    const { selection, world } = call.scene;
    void photoOf(call.frame, selection.people, new Set(world.objects.flatMap((o) => (o.body !== null ? [o.key] : []))), outlines)
      .then((made) => { if (on) setPhoto({ id: call.id, photo: made }); });
    return () => { on = false; };
  }, [flies, call, outlines]);
  const ready = photo !== null && photo.id === call?.id;
  /** The 3D wears the photograph: until then a plain picture of it lies on top. */
  const [worn, setWorn] = useState<string | null>(null);
  const fly: Flying | null = flight === null ? null : {
    kind: flight.kind, going: flight.going && ready, photo: ready ? photo.photo : null,
    from: flight.from ?? (() => null), to: () => null,
    onReady: () => { setWorn(call?.id ?? null); flight.onReady?.(); }, onCover: NOTHING, onEnd: () => { setFlown('landed'); flight.onEnd(); },
  };

  const pick = useCallback((key: string) => onPick?.(key), [onPick]);
  const point = useCallback((key: string | null) => onHover?.(key), [onHover]);
  const there = call !== null && bodies !== null;
  return (
    <div ref={root} className="lv" data-there={there || undefined} data-flying={flight?.going || undefined}>
      {there ? (
        <World
          key={`${call.id} ${flown === 'skipped'}`} scene={call.scene} meshes={bodies.meshes} teams={teams ?? call.teams} view={view} turn={turn} line={line ? call.line3d : null} attacker={line ? a : null} others={line ? others : undefined}
          current={flies ? null : (current ?? attacker)} hover={hover} display={flies ? { ...shown, numbers: false } : shown} look={look} shift={shift} fly={fly} onPick={pick} onHover={point}
        />
      ) : flies ? null : <div className="lv__loading">{loading ?? 'Loading the 3D'}</div>}
      {flies && !flight.from && call !== null && worn !== call.id ? <img className="lv__photo" src={call.frame} alt="The frame from the video" /> : null}
    </div>
  );
}
