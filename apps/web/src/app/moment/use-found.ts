/** Every pass and touch found in a video so far, whichever search found it. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { actionLabel, getPassScan, isActive, PART_LABEL, type PassRecord, type PassScanStatus, type TouchRecord } from '../../passes/pass-scan-api';
import type { PassScans } from '../../passes/use-pass-scans';

export interface Found {
  readonly scanId: string;
  readonly touch: TouchRecord;
  /** What came of it (null: it is not a pass, or was not looked at as one). */
  readonly pass: PassRecord | null;
  /** Likely enough to be shown first. */
  readonly likely: boolean;
}

export function wordsOf({ touch, pass }: Pick<Found, 'touch' | 'pass'>): string {
  const what = touch.action ? actionLabel(touch.action) : pass !== null || touch.kind === 'pass' ? 'Pass' : 'Touch';
  return touch.part !== null ? `${what}, ${PART_LABEL[touch.part] ?? touch.part}` : what;
}

/** How likely it is what it is shown as. */
export const sureOf = ({ touch, pass, likely }: Found): number => (likely && touch.pass_confidence != null ? touch.pass_confidence : (pass ?? touch).confidence);

/** Two of different searches this near (frames) are one. */
const SAME = 4;

/** What each search found, in time order; of what several found, the newest search's. `all`: the newest first. */
export function merge(all: readonly PassScanStatus[]): Found[] {
  const out: Found[] = [];
  for (const { scan, touches, passes } of all) {
    const passOf = new Map((passes ?? []).map((p) => [p.touch_id, p]));
    const before = out.map((f) => f.touch.frame_index);
    for (const touch of touches) {
      if (before.some((f) => Math.abs(f - touch.frame_index) <= SAME)) continue;
      const pass = passOf.get(touch.id) ?? null;
      // Older searches do not say it: there the passes were the likely ones, and before those every likely touch.
      out.push({ scanId: scan.id, touch, pass, likely: touch.likely_pass ?? (passes == null ? touch.shown : pass?.shown === true) });
    }
  }
  return out.sort((a, b) => a.touch.contact_time - b.touch.contact_time);
}

/** The passes of all the searches: the chosen one's as it goes, and each of the others' read once. */
export function useFound(videoId: string | null, scans: PassScans): readonly Found[] {
  const [others, setOthers] = useState<{ readonly of: string | null; readonly read: ReadonlyMap<string, PassScanStatus> }>({ of: videoId, read: new Map() });
  if (others.of !== videoId) setOthers({ of: videoId, read: new Map() });
  const asked = useRef(new Set<string>());
  const wanted = scans.scans.filter((s) => s.id !== scans.selectedId && !isActive(s.state) && s.touches > 0).map((s) => s.id);
  const key = wanted.join(' ');
  useEffect(() => {
    if (videoId === null) return;
    for (const id of key.split(' ')) {
      if (id === '' || asked.current.has(id)) continue;
      asked.current.add(id);
      getPassScan(videoId, id).then(
        (status) => setOthers((o) => (o.of === videoId ? { ...o, read: new Map(o.read).set(id, status) } : o)),
        () => asked.current.delete(id), // it may have been deleted; asked again if it is still listed
      );
    }
  }, [videoId, key]);
  const { status, scans: list } = scans;
  return useMemo(() => {
    const of = (id: string) => (status?.scan.id === id ? status : others.read.get(id));
    return merge(list.map((s) => of(s.id)).filter((s) => s !== undefined));
  }, [list, status, others]);
}
