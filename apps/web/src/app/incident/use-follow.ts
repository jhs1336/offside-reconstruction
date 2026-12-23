/**
 * What runs behind the user while they work: the moment checked, then the
 * camera, the players, where they ran and the ball followed through the
 * seconds round it, one after another, as the plan says is still to do.
 * The backend runs each job; this starts the next when one is done.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { estimateTrackGround, getTrackGround, type TrackGroundRecord } from '../../ground/ground-api';
import { overallProgress } from '../../video/camera-track-api';
import { tracksVersion } from '../../video/player-tracks-api';
import { useBallTrack } from '../../video/use-ball-track';
import { useCameraTrack } from '../../video/use-camera-track';
import { usePlayerTracks } from '../../video/use-player-tracks';
import { messageOf } from '../format';
import { attempt, getPipeline, PARTS, partsToDo, PART_LABEL, stageIn, type Part, type Pipeline } from './plan';
import { useMomentScan } from './use-moment-scan';

interface Progress {
  readonly value: number;
  readonly max: number;
}

export function useFollow({ incidentId, videoId, pts, frame, version, calibration, checkMoment, followPlay, onChange }: {
  readonly incidentId: string;
  /** The incident's video, once it is open (null: it cannot be followed). */
  readonly videoId: string | null;
  readonly pts: readonly number[] | null;
  readonly frame: number | null;
  /** Changes whenever anything else the plan is made from does. */
  readonly version: string;
  /** When the pitch was last saved. */
  readonly calibration: string | null;
  /** May start by itself: checking the moment, and following the play. */
  readonly checkMoment: boolean;
  readonly followPlay: boolean;
  /** Something was found that changes who is where. */
  readonly onChange: () => void;
}) {
  const camera = useCameraTrack(incidentId);
  const people = usePlayerTracks(incidentId);
  const ball = useBallTrack(incidentId);
  const moment = useMomentScan(videoId, pts, frame);
  const [places, setPlaces] = useState<TrackGroundRecord | null>(null);
  const [placing, setPlacing] = useState(false);
  const [placesError, setPlacesError] = useState<string | null>(null);

  const cameraMade = camera.status?.record?.created_at ?? null;
  const tracksMade = tracksVersion(people.status?.record);
  const ballMade = ball.status?.record?.created_at ?? null;
  const placesMade = places?.created_at ?? null;

  // --- the plan, read again whenever anything it is made from changes -----------
  const key = JSON.stringify([incidentId, version, calibration, cameraMade, tracksMade, ballMade, placesMade, moment.madeAt]);
  const [read, setRead] = useState<{ readonly key: string; readonly plan: Pipeline | null } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    getPipeline(incidentId, controller.signal).then(
      (plan) => setRead({ key, plan }),
      // Without a plan nothing starts by itself; every step still works.
      () => !controller.signal.aborted && setRead((r) => ({ key, plan: r?.plan ?? null })),
    );
    return () => controller.abort();
  }, [incidentId, key]);
  const plan = read?.plan?.incident_id === incidentId ? read.plan : null;
  const fresh = read?.key === key;

  // Where everyone ran, as saved.
  const placesAt = stageIn(plan, 'places')?.made_at ?? null;
  useEffect(() => {
    if (placesAt === null) return;
    const controller = new AbortController();
    getTrackGround(incidentId, controller.signal).then((s) => setPlaces(s.record), () => undefined);
    return () => controller.abort();
  }, [incidentId, placesAt]);

  // --- one part after another -----------------------------------------------------
  const [tried, setTried] = useState<ReadonlySet<string>>(new Set());
  /** The user asked for all of it, on an incident that has an answer already. */
  const [asked, setAsked] = useState(false);
  const [sending, setSending] = useState<Part | null>(null);
  const state = { camera: camera.status?.state, tracks: people.status?.state, ball: ball.status?.state };
  const loaded = state.camera !== undefined && state.tracks !== undefined && state.ball !== undefined;
  const running: Part | null =
    state.camera === 'running' ? 'camera' : state.tracks === 'running' ? 'tracks' : state.ball === 'running' ? 'ball' : moment.running ? 'moment' : placing ? 'places' : sending;
  const todo = partsToDo(plan, tried, calibration, running);
  const next = !loaded || !fresh || running !== null || videoId === null ? null
    // Where everyone ran takes a moment and needs nothing new: always.
    : (todo.find((p) => asked || (p === 'places' ? !todo.includes('camera') && !todo.includes('tracks') : p === 'moment' ? checkMoment : followPlay)) ?? null);

  const begin: Readonly<Record<Part, () => Promise<unknown>>> = {
    moment: moment.start,
    camera: () => camera.start({ video_id: videoId! }),
    tracks: () => people.start({ video_id: videoId! }),
    ball: () => ball.start({ video_id: videoId! }),
    places: async () => {
      setPlacing(true);
      setPlacesError(null);
      try {
        setPlaces(await estimateTrackGround(incidentId));
      } catch (err) {
        setPlacesError(messageOf(err));
      } finally {
        setPlacing(false);
      }
    },
  };
  const latest = useRef({ begin, plan });
  useEffect(() => {
    latest.current = { begin, plan };
  });
  useEffect(() => {
    if (next === null) return;
    const stage = stageIn(latest.current.plan, next);
    if (stage !== null) setTried((t) => new Set([...t, attempt(stage, calibration)]));
    setSending(next);
    void latest.current.begin[next]().finally(() => setSending(null));
  }, [next, calibration]);
  if (asked && fresh && loaded && next === null && running === null) setAsked(false);

  // Who is in the air, close calls between the teams and the ball's height come from these.
  const change = useRef(onChange);
  useEffect(() => {
    change.current = onChange;
  });
  const known = useRef<string | null>(null);
  useEffect(() => {
    if (!loaded || plan === null) return;
    const now = JSON.stringify([tracksMade, placesMade ?? placesAt, ballMade]);
    if (known.current !== null && known.current !== now) change.current();
    known.current = now;
  }, [loaded, plan, tracksMade, placesMade, placesAt, ballMade]);

  // --- the camera from the frames around alone, for a pitch this frame leaves in doubt -------
  const { start: startCamera, status: cameraStatus } = camera;
  const cameraRecord = cameraStatus?.record ?? null;
  const alone = cameraRecord !== null && cameraRecord.track.status === 'ok' && cameraStatus?.stale === false && (cameraRecord.calibration_updated_at === null || cameraRecord.request.use_saved === false);
  const followAlone = useCallback(async () => {
    if (videoId !== null) await startCamera({ video_id: videoId, use_saved: false });
  }, [videoId, startCamera]);

  let progress: Progress | null = null;
  if (running === 'camera' && cameraStatus?.progress) progress = { value: overallProgress(cameraStatus.progress) * 100, max: 100 };
  else if (running === 'moment') progress = moment.progress;
  else if (running === 'tracks' || running === 'ball') {
    const p = (running === 'tracks' ? people : ball).status?.progress;
    if (p) progress = { value: p.done, max: p.total };
  }
  const failures: Readonly<Record<Part, string | null | undefined>> = {
    moment: moment.error,
    camera: camera.error ?? (state.camera === 'failed' ? cameraStatus?.error : null),
    tracks: people.error ?? people.status?.error,
    places: placesError,
    ball: ball.error ?? ball.status?.error,
  };
  const failed = (['camera', 'tracks', 'places', 'ball'] as const).find((p) => failures[p] && ['missing', 'outdated'].includes(stageIn(plan, p)?.state ?? '')) ?? null;
  /** Everything that was tried and is still not there, the moment check too. */
  const notMade = PARTS.flatMap((p) => (failures[p] && p !== running && !todo.includes(p) && ['missing', 'outdated'].includes(stageIn(plan, p)?.state ?? '') ? [{ part: p, message: failures[p]! }] : []));
  const result = places?.result ?? null;
  return {
    plan,
    running: running === null ? null : { part: running, label: PART_LABEL[running], after: todo.filter((p) => p !== running && (p !== 'moment' || checkMoment)), progress },
    /** What is still to be made after that, in order, whether or not it may start yet. */
    todo: todo.filter((p) => p !== running),
    asked,
    failed: notMade,
    /** Everyone followed through the seconds around, as saved. */
    tracks: people.status?.record ?? null,
    /** Nothing is running and nothing is about to: what rests on all this can be made. */
    settled: fresh && loaded && running === null && next === null,
    /** Parts of following the play that would run if they were asked for. */
    left: todo.filter((p) => p !== 'moment'),
    can: videoId !== null,
    error: failed === null ? null : { part: failed, message: failures[failed]! },
    /** Run everything still to do, trying again what did not work. */
    start: () => {
      setTried(new Set());
      setAsked(true);
    },
    /** The jobs themselves, with everything each has saved. */
    jobs: { camera, people, ball },
    alone: { madeAt: alone ? cameraMade : null, running: state.camera === 'running', start: followAlone },
    /** Jumps seen anywhere in the seconds followed. */
    jumps: result?.airborne.length ?? null,
    seconds: people.status?.record ? people.status.record.result.frames.length / (ball.status?.record?.result.fps ?? 25) : null,
    ballPoints: ball.status?.record?.result.points ?? null,
  };
}
export type Follow = ReturnType<typeof useFollow>;
