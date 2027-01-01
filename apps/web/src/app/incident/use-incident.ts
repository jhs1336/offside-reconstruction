/** Everything one incident has saved, kept up to date as it changes, and the jobs that make it. */
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { getBodies, type BodyApproach, type BodyPeople, type BodyStatus } from '../../bodies/bodies-api';
import { getAutomaticStatus, getCalibration, warmUpAutomatic, type CalibrationRecord } from '../../calibration/calibration-api';
import { getDetections, getDetectionStatus, placeByHand, resetRole, setRole, warmUpDetection, type DetectionRecord, type PersonRole } from '../../detection/detection-api';
import { returnTo, setMeasuredBodies, type PastAnswer, type ReturnedAnswer } from '../../offside/offside-api';
import { activeJobs, cancelJob, finished, projectOf, startDetection, startReconstruction, startRefresh, Stopped, type Job } from '../../projects/projects-api';
import { useFinalScene } from '../../scene/use-final-scene';
import { useSelection } from '../../selection/use-selection';
import { ApiError } from '../../video/api';
import { useIncidentSequence } from '../../video/use-incident-sequence';
import { messageOf } from '../format';
import { JUST_STARTED, runOf, type Run } from './run';

export const APPROACHES: readonly BodyApproach[] = ['hybrid', 'appearance', 'geometric'];
type Bodies = Readonly<Record<BodyApproach, BodyStatus>>;

/** A result that does not exist yet is an answer, not a failure. */
const orNone = <T>(request: Promise<T>): Promise<T | null> =>
  request.catch((err: unknown) => {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  });

/** Seconds a person's body usually takes, and loading the model: the median over this project's saved runs; hybrid, 11 people in 64 s on an Arc 130V. */
const SECONDS_EACH: Readonly<Record<BodyApproach, number>> = { hybrid: 4.9, appearance: 4.6, geometric: 4.2 };
const LOADING_S = 10;
/** What is left to do when all of it was done ahead. */
const READY_S = 5;
/** And each of the frames around them, when those are used too. */
const SECONDS_A_FRAME = 2;
export const bodySeconds = (approach: BodyApproach, people: number, frames: number, ready = false) => ready && approach === 'hybrid' && frames === 0 ? READY_S : Math.round(LOADING_S + people * (SECONDS_EACH[approach] + 2 * frames * SECONDS_A_FRAME));

export type JobId = 'detect' | 'feet' | 'ahead' | 'bodies' | 'refresh';
/** Something being made in the frame, as the user is told of it. */
export interface Making {
  readonly id: JobId;
  readonly label: string;
  /** Seconds it usually takes, when that is known. */
  readonly usual: number | null;
  /** Said while the time is not known. */
  readonly note?: string;
  readonly run: Run;
}

/** `onFound`: everyone was looked for again, and may have another key. */
export function useIncident(id: string, onFound: () => Promise<unknown>) {
  const video = useIncidentSequence();
  const { open } = video;
  useEffect(() => void open(id), [open, id]);

  // Undefined while loading; null: there is none.
  const [calibration, setCalibration] = useState<CalibrationRecord | null | undefined>(undefined);
  const [detections, setDetections] = useState<DetectionRecord | null | undefined>(undefined);
  const [bodies, setBodies] = useState<Bodies | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [automaticReady, setAutomaticReady] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    Promise.all([orNone(getCalibration(id, signal)), orNone(getDetections(id, signal))]).then(
      ([c, d]) => {
        setCalibration(c);
        setDetections(d);
      },
      (err: unknown) => {
        if (!signal.aborted) setError(messageOf(err));
      },
    );
    return () => controller.abort();
  }, [id]);
  // The models are loaded in the background, so that the first step that needs one does not wait for it.
  const uncalibrated = calibration === null;
  useEffect(() => {
    if (!uncalibrated) return;
    getAutomaticStatus().then((s) => {
      setAutomaticReady(s.available);
      if (s.available) void warmUpAutomatic().catch(() => undefined);
    }, () => undefined);
  }, [uncalibrated]);
  const undetected = detections === null;
  useEffect(() => {
    if (undetected) getDetectionStatus().then((s) => (s.available && !s.loaded ? warmUpDetection() : undefined)).catch(() => undefined);
  }, [undetected]);

  const people = useSelection(id);
  const { reload: reloadPeople, findGround: findFeet } = people;
  const status = people.status;
  const selection = status?.selection ?? null;
  const scene = useFinalScene(id, 'auto', 'live');
  const { reload: reloadScene } = scene;

  const loadBodies = useCallback(async () => {
    const all = await Promise.all(APPROACHES.map((a) => getBodies(id, a)));
    setBodies({ hybrid: all[0], appearance: all[1], geometric: all[2] });
    return APPROACHES.filter((_, i) => all[i].state === 'current' && !all[i].record?.preview);
  }, [id]);
  // Everything after the selection is worked out from it: again whenever it changes.
  const inputs = status?.inputs ?? null;
  const inputsKey = JSON.stringify([inputs?.detections_created_at, inputs?.detections_corrected_at, inputs?.calibration_updated_at]);
  useEffect(() => {
    loadBodies().catch((err: unknown) => setError(messageOf(err)));
  }, [loadBodies, inputsKey]);
  // Following the players can bring back someone who was taken for whoever they stand behind.
  const peopleAt = inputs?.detections_created_at ?? null;
  const readAt = detections?.created_at ?? null;
  useEffect(() => {
    if (peopleAt === null || readAt === null || peopleAt === readAt) return;
    const controller = new AbortController();
    getDetections(id, controller.signal).then(setDetections, () => undefined);
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- read again when the people changed, not when they were read
  }, [id, peopleAt]);
  // Before the change is painted, so that an old answer is never shown as the new one's.
  const seen = useRef(status);
  useLayoutEffect(() => {
    if (seen.current === status) return;
    const first = seen.current === null;
    seen.current = status;
    if (!first) reloadScene();
  }, [status, reloadScene]);

  /** What is being worked on now, and what went wrong last. */
  const [job, setJob] = useState<Making | null>(null);
  const [jobError, setJobError] = useState<{ readonly id: JobId; readonly message: string } | null>(null);
  /** What the user stopped last. */
  const [stopped, setStopped] = useState<JobId | null>(null);
  /** The backend's job behind it, once there is one. */
  const behind = useRef<string | null>(null);
  /** Have something made, and say how far it is. `start` gives the backend's job, `then` reads what it made. */
  const make = useCallback(async (what: Omit<Making, 'run'>, start: () => Promise<Job>, then: () => Promise<unknown>, say: (job: Job) => Partial<Making> = () => ({})) => {
    setJob({ ...what, run: JUST_STARTED });
    setJobError(null);
    setStopped(null);
    try {
      const started = await start();
      behind.current = started.id;
      await finished(started, { onPoll: (j) => setJob({ ...what, run: runOf(j), ...say(j) }) });
      behind.current = null;
      // It is made: there is nothing left to stop.
      setJob((now) => now && { ...now, run: { ...now.run, canStop: false } });
      await then();
    } catch (err) {
      if (err instanceof Stopped) setStopped(what.id);
      else setJobError({ id: what.id, message: messageOf(err) });
    } finally {
      behind.current = null;
      setJob(null);
    }
  }, []);
  /** It says that it is stopping until it has. */
  const stopJob = useCallback(async () => {
    if (behind.current === null) return;
    setJob((now) => now && { ...now, run: { ...now.run, stopping: true } });
    await cancelJob(behind.current).catch((err: unknown) => setError(messageOf(err)));
  }, []);

  const [changing, setChanging] = useState(false);
  const detectUnder = useCallback(
    (start: () => Promise<Job>) => make({ id: 'detect', label: 'Finding everyone and the ball', usual: null, note: 'The first time takes longer' }, start, async () => {
      const [found] = await Promise.all([getDetections(id), onFound()]);
      setDetections(found);
      await reloadPeople();
    }),
    [id, make, reloadPeople, onFound],
  );
  const detect = useCallback(() => detectUnder(async () => startDetection(await projectOf(id))), [id, detectUnder]);
  /** Whoever matters is placed by the user: the way on when nobody can be found. */
  const byHand = useCallback(async () => {
    setJobError(null);
    setChanging(true);
    try {
      setDetections(await placeByHand(id));
      await reloadPeople();
    } catch (err) {
      setJobError({ id: 'detect', message: messageOf(err) });
    } finally {
      setChanging(false);
    }
  }, [id, reloadPeople]);
  /** Their feet were looked for and could not be: everyone stays at the bottom of their box. */
  const [feetFailed, setFeetFailed] = useState(false);
  const findGround = useCallback(async () => {
    const found = await findFeet();
    setFeetFailed(!found);
    return found;
  }, [findFeet]);
  /** What someone is (null: back to what was found). Their team and part are then worked out again. */
  const changeRole = useCallback(
    async (key: string, role: PersonRole | null) => {
      setJobError(null);
      setChanging(true);
      try {
        setDetections(role === null ? await resetRole(id, key) : await setRole(id, key, role));
        await reloadPeople();
      } catch (err) {
        setJobError({ id: 'detect', message: messageOf(err) });
      } finally {
        setChanging(false);
      }
    },
    [id, reloadPeople],
  );

  /** Everything but the video, as it is saved now. */
  const readAgain = useCallback(async () => {
    const [c, d] = await Promise.all([orNone(getCalibration(id)), orNone(getDetections(id)), onFound()]);
    setCalibration(c);
    setDetections(d);
    await Promise.all([loadBodies(), reloadPeople()]);
  }, [id, onFound, loadBodies, reloadPeople]);
  /** Set everything by hand as it was for an earlier answer. */
  const goBack = useCallback(async (past: PastAnswer): Promise<ReturnedAnswer> => {
    setChanging(true);
    try {
      const returned = await returnTo(id, past);
      await readAgain();
      return returned;
    } finally {
      setChanging(false);
    }
  }, [id, readAgain]);
  /** Make again what a replaced model made. */
  const refreshUnder = useCallback(
    (start: () => Promise<Job>) => make({ id: 'refresh', label: 'Getting ready', usual: null }, start, readAgain, ({ stage }) => (stage === null ? {} : { label: stage })),
    [make, readAgain],
  );
  const refresh = useCallback(() => refreshUnder(async () => startRefresh(await projectOf(id))), [id, refreshUnder]);

  // Quick bodies (the backend's `preview`) do not count as made, and are not shown.
  const previews = bodies === null ? [] : APPROACHES.filter((a) => bodies[a].record?.preview);
  const byApproach = bodies === null ? [] : APPROACHES.filter((a) => bodies[a].state !== 'none' && !previews.includes(a));
  const current = bodies === null ? [] : byApproach.filter((a) => bodies[a].state === 'current');
  const shown = scene.scene?.bodies?.preview ? null : (scene.scene?.bodies?.approach ?? null);
  /** The method in use: what is measured, else the best one made, else the usual one. */
  const method: BodyApproach = shown ?? byApproach[0] ?? 'hybrid';
  // Measured where people stand, as the user chose: the answer does not rest on any bodies.
  const without = scene.scene?.offside?.choices.bodies === 'none';
  const staleBodies = !without && byApproach.length > 0 && current.length === 0 ? (bodies![byApproach[0]].reason ?? 'Something they were made from changed.') : null;

  /** Rebuild everyone in 3D: first whatever the bodies rest on that is missing or out of date. */
  const buildUnder = useCallback(
    (approach: BodyApproach, start: () => Promise<Job>, last: Partial<Making>) => make({ id: 'bodies', label: 'Getting ready to rebuild', usual: null }, start, async () => {
      const usable = await loadBodies();
      // The best method made is measured by itself: only another one has to be asked for.
      await setMeasuredBodies(id, usable[0] === approach ? null : approach);
      await reloadPeople();
      // The backend first makes what the bodies rest on: without the landmarks the arms and legs are far more of a guess.
    }, ({ stage, stage_id }) => (stage === null ? {} : stage_id === 'bodies' ? { label: stage, ...last } : { label: stage })),
    [id, make, loadBodies, reloadPeople],
  );
  const build = useCallback(
    (approach: BodyApproach, who: BodyPeople, count: number, frames: number, ready: boolean) =>
      buildUnder(approach, async () => startReconstruction(await projectOf(id), { approach, people: who, frames }), { label: `Rebuilding ${count} people in 3D`, usual: bodySeconds(approach, count, frames, ready) }),
    [id, buildUnder],
  );

  // Opened again while something is being made: it is waited for like something started here.
  useEffect(() => {
    const controller = new AbortController();
    activeJobs(id, controller.signal).then((all) => {
      const under = all.find((j) => j.kind === 'reconstruction' || j.kind === 'detection' || j.kind === 'refresh');
      if (!under || behind.current !== null) return;
      if (under.kind === 'refresh') void refreshUnder(async () => under);
      else if (under.kind === 'detection') void detectUnder(async () => under);
      else {
        const made = new URLSearchParams(under.result_url.split('?')[1]).get('approach');
        void buildUnder(APPROACHES.find((a) => a === made) ?? 'hybrid', async () => under, {});
      }
    }, () => undefined);
    return () => controller.abort();
  }, [id, detectUnder, buildUnder, refreshUnder]);

  /** Look at, and measure, bodies already made another way. */
  const measureOn = useCallback(
    (approach: BodyApproach, usable: readonly BodyApproach[]) => people.change(() => setMeasuredBodies(id, usable[0] === approach ? null : approach)),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `change` keeps its identity
    [id, people.change],
  );

  const onCalibrated = useCallback(
    (record: CalibrationRecord) => {
      setCalibration(record);
      void reloadPeople();
    },
    [reloadPeople],
  );

  return {
    id,
    video,
    incident: video.incident,
    calibration,
    onCalibrated,
    automaticReady,
    detections,
    people: { ...people, findGround, busy: people.busy || changing },
    noFeet: feetFailed && inputs?.placement === 'boxes',
    selection,
    scene,
    bodies: useMemo(() => ({ made: byApproach, current, method, stale: staleBodies, loaded: bodies !== null, madeAt: bodies === null ? null : APPROACHES.map((a) => bodies[a].record?.created_at ?? null).join() }), [byApproach.join(), current.join(), method, staleBodies, bodies]), // eslint-disable-line react-hooks/exhaustive-deps
    /** There are quick bodies, which something outside the app asked for. */
    quickOnes: previews.length > 0,
    /** The record behind the bodies in use: how sure each part is, how tall they are. */
    bodyRecord: bodies?.[method].record ?? null,
    job,
    jobError,
    stopped,
    stopJob,
    /** Loading, or a request that failed outside any job. */
    error: error ?? (status === null ? people.error : null) ?? (video.status === 'error' && video.incident === null ? video.error : null),
    detect,
    byHand,
    changeRole,
    build,
    loadBodies,
    measureOn,
    goBack,
    refresh,
  };
}
export type IncidentData = ReturnType<typeof useIncident>;
