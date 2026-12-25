/** Everything one incident has saved, kept up to date as it changes, and the jobs that make it. */
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { getBodies, type BodyApproach, type BodyPeople, type BodyStatus } from '../../bodies/bodies-api';
import { getAutomaticStatus, getCalibration, warmUpAutomatic, type CalibrationRecord } from '../../calibration/calibration-api';
import { getDetections, getDetectionStatus, resetRole, setRole, warmUpDetection, type DetectionRecord, type PersonRole } from '../../detection/detection-api';
import { setMeasuredBodies } from '../../offside/offside-api';
import { finished, projectOf, startDetection, startReconstruction } from '../../projects/projects-api';
import { useFinalScene } from '../../scene/use-final-scene';
import { useSelection } from '../../selection/use-selection';
import { ApiError } from '../../video/api';
import { useIncidentSequence } from '../../video/use-incident-sequence';
import { messageOf } from '../format';

export const APPROACHES: readonly BodyApproach[] = ['hybrid', 'appearance', 'geometric'];
type Bodies = Readonly<Record<BodyApproach, BodyStatus>>;

/** A result that does not exist yet is an answer, not a failure. */
const orNone = <T>(request: Promise<T>): Promise<T | null> =>
  request.catch((err: unknown) => {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  });

/** Seconds a person's body usually takes (the median over this project's saved runs), and loading the model. */
const SECONDS_EACH: Readonly<Record<BodyApproach, number>> = { hybrid: 6.6, appearance: 4.6, geometric: 4.2 };
const LOADING_S = 10;
/** And each of the frames around them, when those are used too. */
const SECONDS_A_FRAME = 2;

export function useIncident(id: string) {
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
  const { reload: reloadPeople } = people;
  const status = people.status;
  const selection = status?.selection ?? null;
  const scene = useFinalScene(id, 'auto', 'live');
  const { reload: reloadScene } = scene;

  const loadBodies = useCallback(async () => {
    const all = await Promise.all(APPROACHES.map((a) => getBodies(id, a)));
    setBodies({ hybrid: all[0], appearance: all[1], geometric: all[2] });
    return APPROACHES.filter((_, i) => all[i].state === 'current');
  }, [id]);
  // Everything after the selection is worked out from it: again whenever it changes.
  const inputs = status?.inputs ?? null;
  const inputsKey = JSON.stringify([inputs?.detections_created_at, inputs?.detections_corrected_at, inputs?.calibration_updated_at]);
  useEffect(() => {
    loadBodies().catch((err: unknown) => setError(messageOf(err)));
  }, [loadBodies, inputsKey]);
  // Before the change is painted, so that an old answer is never shown as the new one's.
  const seen = useRef(status);
  useLayoutEffect(() => {
    if (seen.current === status) return;
    const first = seen.current === null;
    seen.current = status;
    if (!first) reloadScene();
  }, [status, reloadScene]);

  /** What is being worked on now, and what went wrong last. */
  const [job, setJob] = useState<{ readonly id: 'detect' | 'feet' | 'bodies'; readonly label: string; readonly usual?: string } | null>(null);
  const [jobError, setJobError] = useState<{ readonly id: 'detect' | 'feet' | 'bodies'; readonly message: string } | null>(null);

  const detect = useCallback(async () => {
    setJob({ id: 'detect', label: 'Finding everyone and the ball', usual: 'The first time takes longer' });
    setJobError(null);
    try {
      await finished(await startDetection(await projectOf(id)));
      setDetections(await getDetections(id));
      await reloadPeople();
    } catch (err) {
      setJobError({ id: 'detect', message: messageOf(err) });
    } finally {
      setJob(null);
    }
  }, [id, reloadPeople]);
  /** What someone is (null: back to what was found). Their team and part are then worked out again. */
  const [changing, setChanging] = useState(false);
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

  const byApproach = bodies === null ? [] : APPROACHES.filter((a) => bodies[a].state !== 'none');
  const current = bodies === null ? [] : APPROACHES.filter((a) => bodies[a].state === 'current');
  const shown = scene.scene?.bodies?.approach ?? null;
  /** The method in use: what is measured, else the best one made, else the usual one. */
  const method: BodyApproach = shown ?? byApproach[0] ?? 'hybrid';
  const staleBodies = byApproach.length > 0 && current.length === 0 ? (bodies![byApproach[0]].reason ?? 'Something they were made from changed.') : null;

  /** Rebuild everyone in 3D: first whatever the bodies rest on that is missing or out of date. */
  const build = useCallback(
    async (approach: BodyApproach, who: BodyPeople, count: number, frames: number) => {
      setJobError(null);
      try {
        setJob({ id: 'bodies', label: 'Getting ready to rebuild' });
        // The backend first makes what the bodies rest on: without the landmarks the arms and legs are far more of a guess.
        await finished(await startReconstruction(await projectOf(id), { approach, people: who, frames }), { onStage: ({ stage, done, total }) =>
          setJob(done === total - 1
            ? { id: 'bodies', label: `Rebuilding ${count} people in 3D`, usual: String(Math.round(LOADING_S + count * (SECONDS_EACH[approach] + 2 * frames * SECONDS_A_FRAME))) }
            : { id: 'bodies', label: stage! }) });
        const usable = await loadBodies();
        // The best method made is measured by itself: only another one has to be asked for.
        await setMeasuredBodies(id, usable[0] === approach ? null : approach);
        await reloadPeople();
      } catch (err) {
        setJobError({ id: 'bodies', message: messageOf(err) });
      } finally {
        setJob(null);
      }
    },
    [id, loadBodies, reloadPeople],
  );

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
    people: { ...people, busy: people.busy || changing },
    selection,
    scene,
    bodies: useMemo(() => ({ made: byApproach, current, method, stale: staleBodies, loaded: bodies !== null, madeAt: bodies === null ? null : APPROACHES.map((a) => bodies[a].record?.created_at ?? null).join() }), [byApproach.join(), current.join(), method, staleBodies, bodies]), // eslint-disable-line react-hooks/exhaustive-deps
    /** The record behind the bodies in use: how sure each part is, how tall they are. */
    bodyRecord: bodies?.[method].record ?? null,
    job,
    jobError,
    /** Loading, or a request that failed outside any job. */
    error: error ?? (video.status === 'error' && video.incident === null ? video.error : null),
    detect,
    changeRole,
    build,
    loadBodies,
    measureOn,
  };
}
export type IncidentData = ReturnType<typeof useIncident>;
