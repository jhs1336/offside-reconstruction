/** Correcting things on the footage: what each tool's click does. */
import type { Detection } from '../../detection/detection-api';
import { setBoundary, setMeasuredPart } from '../../offside/offside-api';
import { addPerson, setBall, setPlacement } from '../../selection/selection-api';
import type { P2 } from '../pitch';
import type { Work } from './work';

/** Someone the detector saw but was not sure of, at a click near their feet or on them. */
export function detectionUnder(detections: readonly Detection[], shown: ReadonlySet<string>, [x, y]: P2, slack: number): Detection | null {
  const hits = detections.filter(
    (d) => d.class_name !== 'ball' && !shown.has(d.id) && x > d.box.x_min - slack && x < d.box.x_max + slack && y > d.box.y_min - slack && y < d.box.y_max + slack,
  );
  return hits.sort((a, b) => b.confidence - a.confidence)[0] ?? null;
}

export function useTools(work: Work) {
  const { tool, setTool, id, people, pick, pitch, selection } = work;
  const image = ([x, y]: P2) => [x, y] as const;
  const finish = (ok: boolean, then?: () => void) => {
    if (!ok) return;
    setTool(null);
    then?.();
  };
  const add = async (at: P2) => {
    const known = new Set(selection?.people.map((p) => p.key));
    // Better than a bare spot: someone faintly seen there has an outline, so they can also get a body.
    const faint = detectionUnder(work.detections?.result.detections ?? [], known, at, work.width / 160);
    if (faint !== null) {
      await work.changeRole(faint.id, 'player');
      finish(true, () => pick(faint.id));
      return;
    }
    let added: string | null = null;
    const ok = await people.change(async () => {
      const next = await addPerson(id, { image: image(at), team: null });
      added = next.selection?.people.find((p) => !known.has(p.key))?.key ?? null;
      return next;
    });
    finish(ok, () => added !== null && pick(added));
  };
  return {
    line: (from: P2, to: P2) => {
      if (tool?.id === 'line') pitch.add('line', from, to);
    },
    click: (at: P2) => {
      if (tool === null) return;
      switch (tool.id) {
        case 'corner':
          pitch.add('point', at, at);
          break;
        case 'colour':
          void pitch.settings.sample(at).then(() => setTool(null));
          break;
        case 'add':
          void add(at);
          break;
        case 'place':
          void people.change(() => setPlacement(id, tool.key, image(at))).then((ok) => finish(ok));
          break;
        case 'ball':
          void people.change(() => setBall(id, { image: image(at) })).then((ok) => finish(ok, () => pick('ball')));
          break;
        case 'under':
          void people.change(() => setBall(id, { under_image: image(at) })).then((ok) => finish(ok));
          break;
        case 'boundary':
          void people.change(() => setBoundary(id, { image: image(at) })).then((ok) => finish(ok));
          break;
        case 'part':
          void people.change(() => setMeasuredPart(id, tool.key, { part: tool.part, image: image(at) })).then((ok) => finish(ok));
          break;
      }
    },
  };
}
