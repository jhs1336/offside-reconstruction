/** The flight from the footage into the 3D, over both pictures: it takes off where the frame is on screen and lands where the 3D is. */
import { useCallback, useEffect, useRef, useState, type ReactNode, type RefObject } from 'react';
import { incidentFrameUrl } from '../../video/incidents-api';
import { Button, IconButton } from '../ui/controls';
import type { Rect } from './flight-path';
import type { Flying } from './FlyRig';
import { photoOf, type Photo } from './photo';
import type { WorkProps } from './work';
import { World, type WorldHandle } from './World';

/** Seconds it takes to appear over the footage, and to go from over the 3D: the same picture is under it both times. */
const FADE = 0.22;
/** Outlines still being drawn after this long (ms) are not waited for. */
const PATIENCE = 6000;

/** Into the 3D once more, in the steps that have one. */
export const FlyButton = ({ work, children }: WorkProps & { readonly children?: ReactNode }) =>
  ['bodies', 'offside'].includes(work.step.id) ? <IconButton icon="fly" label="Fly in from the footage" disabled={!work.canFly} onClick={work.fly}>{children}</IconButton> : null;

export function Flight({ work, world }: WorkProps & { readonly world: RefObject<WorldHandle | null> }) {
  const { id, scene3d, meshes, selection, silhouettes, flight, takeOff, land } = work;
  const root = useRef<HTMLDivElement>(null);
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [landing, setLanding] = useState(false);
  const going = flight?.going === true;

  // --- the photograph, once everyone's outline is known ---------------------------
  const [waited, setWaited] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setWaited(true), PATIENCE);
    return () => clearTimeout(timer);
  }, []);
  const outlines = silhouettes?.bodies ?? null;
  const set = waited || outlines !== null || meshes === null;
  const asked = useRef(false);
  useEffect(() => {
    if (!set || asked.current || selection === null || scene3d === null) return;
    asked.current = true;
    const withBody = new Set(scene3d.world.objects.flatMap((o) => (o.body !== null ? [o.key] : [])));
    // Without the photograph there is nothing to fly out of.
    photoOf(incidentFrameUrl(id), selection.people, withBody, outlines).then(setPhoto, land);
  }, [set, outlines, id, selection, scene3d, land]);
  useEffect(() => () => {
    photo?.frame.dispose();
    photo?.empty.dispose();
  }, [photo]);

  // --- where it starts and ends, on its own canvas ----------------------------------
  const here = (r: { readonly x: number; readonly y: number; readonly width: number; readonly height: number } | null): Rect | null => {
    const o = root.current?.getBoundingClientRect();
    return r === null || !o || r.width === 0 ? null : { x: r.x - o.x, y: r.y - o.y, width: r.width, height: r.height };
  };
  /** Where the frame was when it took off: the pictures under it are laid out anew at that moment. */
  const start = useRef<Rect | null>(null);
  const end = useCallback(() => setLanding(true), []);
  useEffect(() => {
    if (!landing) return;
    const timer = setTimeout(land, FADE * 1000);
    return () => clearTimeout(timer);
  }, [landing, land]);
  useEffect(() => {
    if (!going) return;
    const key = (e: KeyboardEvent) => {
      if (!['Escape', ' ', 'Enter'].includes(e.key)) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      end();
    };
    document.addEventListener('keydown', key, true);
    return () => document.removeEventListener('keydown', key, true);
  }, [going, end]);

  if (flight === null || scene3d === null) return null;
  const fly: Flying = {
    kind: flight.kind,
    photo,
    going,
    from: () => start.current ?? here(work.picture.current?.place() ?? null),
    to: () => here(world.current?.place() ?? null),
    onReady: () => {
      start.current = here(work.picture.current?.place() ?? null);
      // It lands in the 3D: with only the footage chosen, there would be nowhere to.
      if (work.layout.show === 'footage') work.setLayout({ show: 'both' });
      takeOff();
    },
    onCover: ({ x, y, width, height }) => {
      const el = root.current;
      if (el === null) return;
      const [right, bottom] = [el.clientWidth - x - width, el.clientHeight - y - height];
      el.style.clipPath = Math.max(x, y, right, bottom) < 0.5 ? '' : `inset(${y}px ${right}px ${bottom}px ${x}px)`;
    },
    onEnd: end,
  };
  const offside = flight.kind === 'offside';
  return (
    <div
      ref={root} className="flight" data-going={going || undefined} data-landing={landing || undefined} style={{ transitionDuration: `${FADE}s` }}
      role="region" aria-label="Flying into the 3D" inert={!going} onClick={end}
    >
      <World
        scene={scene3d} meshes={meshes} teams={work.teams} view={work.view.id} line={offside ? work.line3d : null} attacker={offside ? work.attacker : null} others={offside ? work.others : undefined}
        current={work.current} hover={null} display={{ ...work.display, numbers: false, unsure: false }} fly={fly} onPick={end} onHover={() => undefined}
      />
      <Button kind="quiet" onClick={end}>Skip</Button>
    </div>
  );
}
