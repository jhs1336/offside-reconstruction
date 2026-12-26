/**
 * What runs behind the user while they work: the moment checked, then the
 * camera, the players, where they ran and the ball followed through the
 * seconds round it, one after another, as the plan says is still to do.
 * The backend runs each as a job; this starts the next when one is done.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { getTrackGround, type TrackGroundRecord } from '../../ground/ground-api';
import { activeJobs, cancelJob, finished, projectOf, startTracking, Stopped, type Job, type TrackingPart } from '../../projects/projects-api';
import { overallProgress, stageText } from '../../video/camera-track-api';
import { tracksVersion } from '../../video/player-tracks-api';
import { useBallTrack } from '../../video/use-ball-track';
import { useCameraTrack } from '../../video/use-camera-track';
import { usePlayerTracks } from '../../video/use-player-tracks';
import { messageOf } from '../format';
import { attempt, getPipeline, PARTS, partsToDo, PART_LABEL, stageIn, type Part, type Pipeline } from './plan';
import { JUST_STARTED, runOf, type Run } from './run';
import { useMomentScan } from './use-moment-scan';

const FOLLOWED = ['camera', 'tracks', 'places', 'ball'] as const;

export function useFollow({ incidentId, videoId, pts, frame, version, calibration, checkMoment, followPlay, ready, held, keepHeld, onChange }: {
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
  /** Whether the user stopped it is known. */
  readonly ready: boolean;
  /** The user stopped it: nothing more starts by itself until they go on with it, on this incident. */
  readonly held: boolean;
  readonly keepHeld: (held: boolean) => void;
  /** Something was found that changes who is where. */
  readonly onChange: () => void;
}) {
  const camera = useCameraTrack(incidentId);
  const people = usePlayerTracks(incidentId);
  const ball = useBallTrack(incidentId);
  const moment = useMomentScan(videoId, pts, frame);
  const [places, setPlaces] = useState<TrackGroundRecord | null>(null);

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
  /** What this has started and waits for, how far the backend says it is, and what went wrong. */
  const [making, setMaking] = useState<readonly Part[]>([]);
  const [jobs, setJobs] = useState<Partial<Record<Part, Job | null>>>({});
  const [problems, setProblems] = useState<Partial<Record<Part, string>>>({});
  const state = { camera: camera.status?.state, tracks: people.status?.state, ball: ball.status?.state };
  // One that could not be read is not waited for: the plan says what is there.
  const loaded = [camera, people, ball].every((s) => s.status !== null || s.error !== null);
  const running: Part | null =
    state.camera === 'running' ? 'camera' : state.tracks === 'running' ? 'tracks' : state.ball === 'running' ? 'ball' : moment.running ? 'moment' : (making[0] ?? null);
  const todo = partsToDo(plan, tried, calibration, running);
  const next = held || !ready || !loaded || !fresh || running !== null || videoId === null ? null
    // Where everyone ran takes a moment and needs nothing new: always.
    : (todo.find((p) => asked || (p === 'places' ? !todo.includes('camera') && !todo.includes('tracks') : p === 'moment' ? checkMoment : followPlay)) ?? null);

  const reload = { camera: camera.reload, tracks: people.reload, ball: ball.reload, places: async () => setPlaces((await getTrackGround(incidentId)).record) };
  const leaving = useRef<AbortController | null>(null);
  /** Jobs this page waits for. */
  const waiting = useRef(new Set<string>());
  useEffect(() => {
    const controller = new AbortController();
    leaving.current = controller;
    return () => controller.abort();
  }, [incidentId]);
  /** It was not made, and nothing is wrong with it: it is still to do. */
  const again = (part: Part) => setTried((t) => new Set([...t].filter((a) => !a.startsWith(`${part}|`))));
  /** Have one part made in the background, and read it once it is there. `under`: the job that makes it already. */
  const follow = async (part: TrackingPart, useSaved = true, under?: Job) => {
    const signal = leaving.current?.signal;
    setMaking((m) => [...m, part]);
    setProblems((p) => ({ ...p, [part]: undefined }));
    try {
      const job = under ?? (await startTracking(await projectOf(incidentId), { parts: [part], use_saved: useSaved }));
      waiting.current.add(job.id);
      await finished(job, { onPoll: (j) => setJobs((all) => ({ ...all, [part]: j })), signal });
    } catch (err) {
      if (signal?.aborted) return;
      if (err instanceof Stopped) again(part);
      else setProblems((p) => ({ ...p, [part]: messageOf(err) }));
    }
    // Before it counts as made: what comes next is decided from what is there.
    if (!signal?.aborted) await reload[part]().catch(() => undefined);
    setJobs((all) => ({ ...all, [part]: null }));
    setMaking((m) => m.filter((p) => p !== part));
  };
  const begin: Readonly<Record<Part, () => Promise<unknown>>> = {
    moment: async () => {
      setMaking((m) => [...m, 'moment']);
      await moment.start();
      setMaking((m) => m.filter((p) => p !== 'moment'));
    },
    camera: () => follow('camera'),
    tracks: () => follow('tracks'),
    ball: () => follow('ball'),
    places: () => follow('places'),
  };
  const latest = useRef({ begin, plan, follow });
  useEffect(() => {
    latest.current = { begin, plan, follow };
  });
  // Opened again while a part is being made: its job is waited for like one of this page's own.
  useEffect(() => {
    const controller = new AbortController();
    activeJobs(incidentId, controller.signal).then((all) => {
      const job = all.find((j) => j.kind === 'tracking' && j.state === 'running');
      const part = FOLLOWED.find((p) => p === job?.stage_id);
      if (job && part && !waiting.current.has(job.id)) void latest.current.follow(part, true, job);
    }, () => undefined);
    return () => controller.abort();
  }, [incidentId]);
  useEffect(() => {
    if (next === null) return;
    const stage = stageIn(latest.current.plan, next);
    if (stage !== null) setTried((t) => new Set([...t, attempt(stage, calibration)]));
    void latest.current.begin[next]();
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
  const { status: cameraStatus } = camera;
  const cameraRecord = cameraStatus?.record ?? null;
  const alone = cameraRecord !== null && cameraRecord.track.status === 'ok' && cameraStatus?.stale === false && (cameraRecord.calibration_updated_at === null || cameraRecord.request.use_saved === false);
  const followAlone = useCallback(async () => {
    if (videoId !== null) await latest.current.follow('camera', false);
  }, [videoId]);

  let run: Run = JUST_STARTED;
  const job = running === null ? null : (jobs[running] ?? null);
  if (running === 'moment') {
    run = { share: moment.share, since: moment.since, from: null, detail: moment.detail, canStop: moment.running, stopping: moment.stopping };
  } else if (running !== null) {
    // Without a job, something else started it (the developer tools): it can be watched, not stopped.
    const p = job?.progress ?? (running === 'places' ? null : { camera, tracks: people, ball }[running].status?.progress) ?? null;
    let share: number | null = null;
    let detail: string | null = null;
    const onCamera = (at: { readonly done: number; readonly total: number }, stage: string | null | undefined) => overallProgress({ stage: stage ?? 'queued', done: at.done, total: at.total });
    if (p !== null && running === 'camera') {
      const stage = (job === null ? cameraStatus?.progress?.stage : job.progress?.part) ?? 'queued';
      share = onCamera(p, stage);
      detail = stageText(stage);
    } else if (p !== null && p.total > 1) {
      share = p.done / p.total;
      detail = `Frame ${p.done} of ${p.total}`;
    }
    run = job === null ? { ...JUST_STARTED, share, detail } : runOf(job, running === 'camera' ? (at) => onCamera(at, at.part) : undefined, detail);
  }
  /** The backend remembers a part that was stopped as one that failed. */
  const wrong = (error: string | null | undefined) => (error === new Stopped().message ? null : error);
  const failures: Readonly<Record<Part, string | null | undefined>> = {
    moment: moment.error,
    camera: problems.camera ?? camera.error ?? (state.camera === 'failed' ? wrong(cameraStatus?.error) : null),
    tracks: problems.tracks ?? people.error ?? wrong(people.status?.error),
    places: problems.places,
    ball: problems.ball ?? ball.error ?? wrong(ball.status?.error),
  };
  const failed = FOLLOWED.find((p) => failures[p] && ['missing', 'outdated'].includes(stageIn(plan, p)?.state ?? '')) ?? null;
  /** Everything that was tried and is still not there, the moment check too. */
  const notMade = PARTS.flatMap((p) => (failures[p] && p !== running && !todo.includes(p) && ['missing', 'outdated'].includes(stageIn(plan, p)?.state ?? '') ? [{ part: p, message: failures[p]! }] : []));
  const result = places?.result ?? null;
  return {
    plan,
    running: running === null ? null : { part: running, label: PART_LABEL[running], after: todo.filter((p) => p !== running && (p !== 'moment' || checkMoment)), run },
    /** What is still to be made after that, in order, whether or not it may start yet. */
    todo: todo.filter((p) => p !== running),
    asked,
    /** Stopped by the user, with something still to be made. */
    held: held && running === null && todo.length > 0,
    failed: notMade,
    /** Everyone followed through the seconds around, as saved. */
    tracks: people.status?.record ?? null,
    /** Nothing is running and nothing is about to: what rests on all this can be made. */
    settled: fresh && ready && loaded && running === null && next === null,
    /** Parts of following the play that would run if they were asked for. */
    left: todo.filter((p) => p !== 'moment'),
    can: videoId !== null,
    error: failed === null ? null : { part: failed, message: failures[failed]! },
    /** Run everything still to do, trying again what did not work. */
    start: () => {
      setTried(new Set());
      setAsked(true);
      keepHeld(false);
    },
    /** Stop what runs. `hold`: and start nothing after it, until the user goes on with it. */
    stop: async (hold = true) => {
      if (running === null) return;
      // On a finished incident nothing starts by itself anyway.
      if (hold) keepHeld(checkMoment || followPlay);
      setAsked(false);
      if (running === 'moment') {
        again('moment');
        await moment.stop();
      } else if (job !== null) {
        const stopping = await cancelJob(job.id).catch(() => null);
        if (stopping !== null) setJobs((all) => (all[running] ? { ...all, [running]: stopping } : all));
      }
    },
    /** Read again what was followed: something else has made it again. */
    readAgain: () => Promise.all(FOLLOWED.map((part) => reload[part]().catch(() => undefined))),
    /** The jobs themselves, with everything each has saved. */
    jobs: { camera, people, ball },
    alone: { madeAt: alone ? cameraMade : null, running: state.camera === 'running' || making.includes('camera'), start: followAlone },
    /** Jumps seen anywhere in the seconds followed. */
    jumps: result?.airborne.length ?? null,
    seconds: people.status?.record ? people.status.record.result.frames.length / (ball.status?.record?.result.fps ?? 25) : null,
    ballPoints: ball.status?.record?.result.points ?? null,
  };
}
export type Follow = ReturnType<typeof useFollow>;
