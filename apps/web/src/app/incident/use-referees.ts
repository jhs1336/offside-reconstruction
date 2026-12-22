/**
 * Referees this frame alone took for players. The detector looks at each
 * frame by itself; the tracks keep what it said of someone through the
 * seconds around, and together those say referee where one frame did not.
 * On labelled matches (GSR valid and test, 9 stretches of play) this
 * changed 13 of the 15 referees taken for players, and none of 22,000 players.
 */
import { useEffect, useMemo, useState } from 'react';
import type { BoundingBox, DetectionRecord, PersonRole } from '../../detection/detection-api';
import { getFrameTeams, type TeamMember } from '../../teams/teams-api';
import type { PlayerTrackRecord } from '../../video/player-tracks-api';

/** The same person in the frame and in the tracks: their boxes overlap by this much. */
const SAME = 0.5;
/** A track shorter than this (frames) says little more than the frame does. */
const LEAST = 25;
/**
 * Referee need not lead the vote of someone in neither team's kit: this share
 * of it, and a shirt this far from both kits (0 to 1), will do. The few real
 * players with such a share wear their own kit, within 0.3 of it. A referee
 * counted as a player draws a kit towards his own shirt, so 0.35 is already far.
 */
const SHARE = 0.4;
const OTHER_KIT = 0.35;

export function overlap(a: BoundingBox, b: BoundingBox): number {
  const across = Math.min(a.x_max, b.x_max) - Math.max(a.x_min, b.x_min);
  const down = Math.min(a.y_max, b.y_max) - Math.max(a.y_min, b.y_min);
  if (across <= 0 || down <= 0) return 0;
  const area = (q: BoundingBox) => (q.x_max - q.x_min) * (q.y_max - q.y_min);
  return (across * down) / (area(a) + area(b) - across * down);
}

/** Whoever is down as a player and the seconds around show as a referee. Nobody the user has set. */
export function refereesIn(detections: DetectionRecord | null, tracks: PlayerTrackRecord | null, kits: readonly Pick<TeamMember, 'key' | 'distances'>[]): readonly string[] {
  if (detections === null || tracks === null) return [];
  const here = tracks.result.observations.filter((o) => o.frame_index === tracks.incident_frame_index);
  const byId = new Map((tracks.result.tracks ?? []).map((t) => [t.track_id, t]));
  return detections.result.detections.flatMap((d) => {
    if (d.source === 'corrected' || (d.class_name !== 'player' && d.class_name !== 'person')) return [];
    const [best] = here.map((o) => ({ id: o.track_id, by: overlap(o.detection.box, d.box) })).sort((a, b) => b.by - a.by);
    const track = best !== undefined && best.by >= SAME ? byId.get(best.id) : undefined;
    if (track === undefined || track.observations < LEAST) return [];
    const votes = Object.values(track.class_votes);
    const referee = track.class_votes.referee ?? 0;
    if (referee > 0 && referee >= Math.max(...votes)) return [d.id];
    const apart = kits.find((k) => k.key === d.id)?.distances ?? null;
    const odd = apart !== null && Math.min(...apart) >= OTHER_KIT;
    return odd && referee >= SHARE * votes.reduce((sum, v) => sum + v, 0) ? [d.id] : [];
  });
}

export function useReferees({ id, detections, tracks, kitsMade, automatic, busy, done, remember, changeRole }: {
  readonly id: string;
  readonly detections: DetectionRecord | null;
  readonly tracks: PlayerTrackRecord | null;
  /** When the teams were last worked out: the kits come from there. */
  readonly kitsMade: string | null;
  /** Mark them without asking; otherwise they are only pointed out. */
  readonly automatic: boolean;
  readonly busy: boolean;
  /** Marked here before: undone by the user, they stay as the user left them. */
  readonly done: readonly string[];
  readonly remember: (keys: readonly string[]) => void;
  readonly changeRole: (key: string, role: PersonRole) => Promise<void>;
}) {
  const made = detections?.created_at ?? null;
  const wanted = made === null || tracks === null ? null : `${id}|${made}|${kitsMade}`;
  const [kits, setKits] = useState<{ readonly of: string; readonly members: readonly TeamMember[] } | null>(null);
  useEffect(() => {
    if (wanted === null) return;
    const controller = new AbortController();
    const answered = (members: readonly TeamMember[]) => !controller.signal.aborted && setKits({ of: wanted, members });
    // Without the kits the tracks' own vote still counts.
    getFrameTeams(id, controller.signal).then((s) => answered(s.record?.result.members ?? []), () => answered([]));
    return () => controller.abort();
  }, [id, wanted]);
  const known = wanted !== null && kits?.of === wanted;
  const seen = useMemo(() => (known ? refereesIn(detections, tracks, kits!.members) : []), [known, detections, tracks, kits]);
  const name = (key: string) => `${made}|${key}`;
  const fresh = seen.filter((key) => !done.includes(name(key)));

  const [marking, setMarking] = useState(false);
  const todo = automatic && !busy && !marking ? fresh.join() : '';
  useEffect(() => {
    if (todo === '') return;
    const keys = todo.split(',');
    remember(keys.map((key) => `${made}|${key}`));
    setMarking(true);
    void (async () => {
      for (const key of keys) await changeRole(key, 'referee');
      setMarking(false);
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once for each set of people
  }, [todo]);

  return {
    /** Not marked, as this incident is finished: the user decides. */
    suggested: fresh as readonly string[],
    /** Marked from the seconds around, not by the user. */
    marked: (key: string) => done.includes(name(key)),
    /** Whoever this changes is not settled yet: bodies wait for it. */
    pending: automatic && wanted !== null && (!known || marking || fresh.length > 0),
  };
}
