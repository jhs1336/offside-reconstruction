import { useEffect, useState } from 'react';
import { getPitchTemplate, type PitchLine } from './calibration-api';
import { getFieldSettings, saveFootball, type FootballSettings } from './field-settings-api';

export interface FootballState {
  readonly loaded: boolean;
  /** Null: the video's soccer pitch is not on a football field. */
  readonly football: FootballSettings | null;
  /** The template's lines with the football field's, when it is on one. */
  readonly lines: readonly PitchLine[] | null;
  /** Changes whenever the setting does, for refitting. */
  readonly key: string;
  readonly save: (football: FootballSettings | null) => Promise<void>;
}

/** The video's football field setting, and the football lines a manual calibration can draw over. */
export function useFootball(videoId: string): FootballState {
  const [loaded, setLoaded] = useState(false);
  const [football, setFootball] = useState<FootballSettings | null>(null);
  const [lines, setLines] = useState<readonly PitchLine[] | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getFieldSettings(videoId, controller.signal).then(
      (s) => {
        setFootball(s.football ?? null);
        setLoaded(true);
      },
      () => {
        if (!controller.signal.aborted) setLoaded(true);
      },
    );
    return () => controller.abort();
  }, [videoId]);

  const standard = football?.standard ?? null;
  useEffect(() => {
    if (standard === null) return;
    const controller = new AbortController();
    getPitchTemplate(controller.signal, standard).then(
      (t) => setLines(t.lines ?? null),
      () => undefined,
    );
    return () => controller.abort();
  }, [standard]);

  return {
    loaded,
    football,
    lines: standard === null ? null : lines,
    key: football === null ? 'soccer' : JSON.stringify(football),
    save: async (next) => {
      const s = await saveFootball(videoId, next);
      setFootball(s.football ?? null);
    },
  };
}
