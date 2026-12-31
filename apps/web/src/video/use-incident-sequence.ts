import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, getVideo, listFrames, type VideoSummary } from './api';
import {
  getIncident,
  openIncidentVideo,
  verifyIncident,
  type IncidentRecord,
  type IncidentVerification,
} from './incidents-api';
import { buildTimeline, type Timeline } from './timeline';

const POLL_MS = 500;
const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * idle: nothing opened. loading/probing: opening the source video.
 * ready: frames can be decoded. unavailable: only the stored frame can be
 * shown (source missing, moved or unreadable). error: something else failed.
 */
export type SequenceStatus = 'idle' | 'loading' | 'probing' | 'ready' | 'unavailable' | 'error';

export interface IncidentSequenceState {
  readonly incident: IncidentRecord | null;
  readonly video: VideoSummary | null;
  readonly timeline: Timeline | null;
  readonly verification: IncidentVerification | null;
  readonly status: SequenceStatus;
  readonly error: string | null;
  readonly open: (incidentId: string) => Promise<void>;
}

/**
 * Open a stored incident: fetch its record, reload its source video, wait
 * for the probe, then fetch the frame list and check the reopened video
 * against the stored frame. Opening another incident abandons this one.
 */
export function useIncidentSequence(): IncidentSequenceState {
  const [incident, setIncident] = useState<IncidentRecord | null>(null);
  const [video, setVideo] = useState<VideoSummary | null>(null);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [verification, setVerification] = useState<IncidentVerification | null>(null);
  const [status, setStatus] = useState<SequenceStatus>('idle');
  const [error, setError] = useState<string | null>(null);
  const generation = useRef(0);

  useEffect(() => {
    const ref = generation;
    return () => {
      ref.current += 1; // stop polling after unmount
    };
  }, []);

  const open = useCallback(async (incidentId: string) => {
    generation.current += 1;
    const mine = generation.current;
    const current = () => mine === generation.current;

    // The same one again, as its video has come: what is on screen stays.
    setIncident((now) => (now?.id === incidentId ? now : null));
    setVideo(null);
    setTimeline(null);
    setVerification(null);
    setError(null);
    setStatus('loading');
    try {
      const record = await getIncident(incidentId);
      if (!current()) return;
      setIncident(record);

      let summary: VideoSummary;
      try {
        summary = await openIncidentVideo(incidentId);
      } catch (err) {
        if (!current()) return;
        if (err instanceof ApiError && (err.status === 403 || err.status === 409)) {
          setStatus('unavailable');
          setError(err.message);
          return;
        }
        throw err;
      }
      while (summary.status === 'probing') {
        if (!current()) return;
        setVideo(summary);
        setStatus('probing');
        await sleep(POLL_MS);
        if (!current()) return;
        summary = await getVideo(summary.id);
      }
      if (!current()) return;
      setVideo(summary);
      if (summary.status === 'failed') {
        setStatus('unavailable');
        setError(summary.error ?? 'The source video could not be probed.');
        return;
      }
      const [frames, check] = await Promise.all([
        listFrames(summary.id),
        verifyIncident(incidentId, summary.id),
      ]);
      if (!current()) return;
      setTimeline(buildTimeline(frames));
      setVerification(check);
      setStatus('ready');
    } catch (err) {
      if (current()) {
        setStatus('error');
        setError(err instanceof Error ? err.message : String(err));
      }
    }
  }, []);

  return { incident, video, timeline, verification, status, error, open };
}
