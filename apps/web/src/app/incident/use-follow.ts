/**
 * Following the play through the seconds around the moment: the camera
 * first (its cuts split everyone's tracks, and places on the pitch need
 * it), then the people, then the ball (which leaves the people out).
 */
import { useEffect, useRef, useState } from 'react';
import { useTrackGround } from '../../ground/use-ground-positions';
import { overallProgress } from '../../video/camera-track-api';
import { tracksVersion } from '../../video/player-tracks-api';
import { useBallTrack } from '../../video/use-ball-track';
import { useCameraTrack } from '../../video/use-camera-track';
import { usePlayerTracks } from '../../video/use-player-tracks';

type Part = 'camera' | 'people' | 'ball';
const ORDER: readonly Part[] = ['camera', 'people', 'ball'];
const WHAT: Readonly<Record<Part, string>> = { camera: 'Following the camera', people: 'Following the players', ball: 'Following the ball' };

export function useFollow(incidentId: string | null, videoId: string | null, onDone: () => void) {
  const camera = useCameraTrack(incidentId);
  const people = usePlayerTracks(incidentId);
  const ball = useBallTrack(incidentId);
  const tracks = tracksVersion(people.status?.record);
  const cameraMade = camera.status?.record?.created_at ?? null;
  const ground = useTrackGround(incidentId, tracks !== null && cameraMade !== null ? `${tracks}|${cameraMade}` : null);
  const states = { camera: camera.status, people: people.status, ball: ball.status };

  /** The part this visit asked for, and when the result it had then was made. */
  const [asked, setAsked] = useState<{ readonly part: Part; readonly sent: boolean } | null>(null);
  const begin = { camera: camera.start, people: people.start, ball: ball.start };
  const latest = useRef(begin);
  useEffect(() => {
    latest.current = begin;
  });
  // One part after another: each starts when the one before it has finished.
  const state = asked === null ? null : (states[asked.part]?.state ?? null);
  const refused = asked === null ? null : { camera, people, ball }[asked.part].error;
  useEffect(() => {
    if (asked === null || videoId === null) return;
    if (!asked.sent) {
      let on = true;
      void latest.current[asked.part]({ video_id: videoId }).then(() => on && setAsked({ ...asked, sent: true }));
      return () => {
        on = false;
      };
    }
    if (refused !== null || state === 'failed') setAsked(null);
    else if (state === 'done') {
      const after = ORDER[ORDER.indexOf(asked.part) + 1];
      setAsked(after === undefined ? null : { part: after, sent: false });
    }
    return undefined;
  }, [asked, state, refused, videoId]);

  const running = ORDER.find((p) => states[p]?.state === 'running') ?? asked?.part ?? null;
  const made = ORDER.every((p) => states[p]?.record != null);
  const groundMade = ground.record?.created_at ?? null;
  const done = useRef(onDone);
  useEffect(() => {
    done.current = onDone;
  });
  // Who is in the air comes from the places along the tracks, and the ball's height from its path.
  const ballMade = ball.status?.record?.created_at ?? null;
  const known = useRef<string | null>(null);
  useEffect(() => {
    if (groundMade === null && ballMade === null) return;
    const key = `${groundMade}|${ballMade}`;
    if (known.current !== null && known.current !== key) done.current();
    known.current = key;
  }, [groundMade, ballMade]);

  let progress: { readonly value: number; readonly max: number } | null = null;
  if (running === 'camera' && camera.status?.progress) progress = { value: overallProgress(camera.status.progress) * 100, max: 100 };
  else if (running !== null && running !== 'camera') {
    const p = states[running]?.progress;
    if (p) progress = { value: p.done, max: p.total };
  }
  const failed = ORDER.find((p) => states[p]?.state === 'failed') ?? null;
  const result = ground.record?.result ?? null;
  return {
    /** The camera, the people and the ball are all followed. */
    made,
    running: running === null ? null : { part: ORDER.indexOf(running) + 1, of: ORDER.length, label: WHAT[running], progress },
    /** The pitch changed after the camera was followed. */
    outdated: made && camera.status?.stale === true,
    error: camera.error ?? people.error ?? ball.error ?? (failed !== null ? (states[failed]?.error ?? 'It did not finish.') : null) ?? ground.error,
    can: videoId !== null,
    /** From the first part that is missing; from the camera again when the pitch changed, as everything rests on it. */
    start: () => setAsked({ part: camera.status?.stale ? 'camera' : (ORDER.find((p) => states[p]?.record == null) ?? 'camera'), sent: false }),
    /** Jumps seen anywhere in the seconds followed. */
    jumps: result?.airborne.length ?? null,
    seconds: people.status?.record ? people.status.record.result.frames.length / (ball.status?.record?.result.fps ?? 25) : null,
    ballPoints: ball.status?.record?.result.points ?? null,
  };
}
export type Follow = ReturnType<typeof useFollow>;
