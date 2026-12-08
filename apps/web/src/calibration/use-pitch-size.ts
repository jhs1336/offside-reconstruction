import { useEffect, useState } from 'react';
import { getFieldSettings, savePitchSize, type FieldSettingsSaved } from './field-settings-api';

export interface PitchSizeState {
  readonly loaded: boolean;
  /** The size saved for the video; null where unknown. */
  readonly length: number | null;
  readonly width: number | null;
  /** Changes whenever the saved size does, for refitting. */
  readonly key: string;
  /** Resolves with what the change did to the video's saved calibrations. */
  readonly save: (length: number | null, width: number | null) => Promise<FieldSettingsSaved>;
}

/** The pitch size saved for a video (unknown until entered). */
export function usePitchSize(videoId: string): PitchSizeState {
  const [loaded, setLoaded] = useState(false);
  const [size, setSize] = useState<{ length: number | null; width: number | null }>({ length: null, width: null });
  useEffect(() => {
    const controller = new AbortController();
    getFieldSettings(videoId, controller.signal).then(
      (s) => {
        setSize({ length: s.pitch_length ?? null, width: s.pitch_width ?? null });
        setLoaded(true);
      },
      () => {
        if (!controller.signal.aborted) setLoaded(true);
      },
    );
    return () => controller.abort();
  }, [videoId]);
  return {
    loaded,
    ...size,
    key: `${size.length ?? '?'}x${size.width ?? '?'}`,
    save: async (length, width) => {
      const s = await savePitchSize(videoId, length, width);
      setSize({ length: s.pitch_length ?? null, width: s.pitch_width ?? null });
      return s;
    },
  };
}
