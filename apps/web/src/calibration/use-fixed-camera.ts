import { useCallback, useEffect, useState } from 'react';
import { getFieldSettings, getVideoCamera, saveFixedCamera, type VideoCamera } from './field-settings-api';

export interface FixedCameraState {
  readonly loaded: boolean;
  /** The video's camera never moves (it pans, tilts and zooms by software). */
  readonly fixed: boolean;
  /** Where the video's calibrated frames put it; null until read. */
  readonly camera: VideoCamera | null;
  /** Changes whenever the setting does, for refitting. */
  readonly key: string;
  readonly save: (fixed: boolean) => Promise<void>;
  /** Read where the camera is again (after a calibration is saved). */
  readonly reload: () => void;
}

/** The video's fixed-camera setting, and where its calibrated frames put the camera. */
export function useFixedCamera(videoId: string): FixedCameraState {
  const [loaded, setLoaded] = useState(false);
  const [fixed, setFixed] = useState(false);
  const [camera, setCamera] = useState<VideoCamera | null>(null);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getFieldSettings(videoId, controller.signal).then(
      (s) => {
        setFixed(s.fixed_camera ?? false);
        setLoaded(true);
      },
      () => {
        if (!controller.signal.aborted) setLoaded(true);
      },
    );
    return () => controller.abort();
  }, [videoId]);

  useEffect(() => {
    const controller = new AbortController();
    getVideoCamera(videoId, controller.signal).then(setCamera, () => undefined);
    return () => controller.abort();
  }, [videoId, version, fixed]);

  const reload = useCallback(() => setVersion((v) => v + 1), []);
  return {
    loaded,
    fixed,
    camera,
    key: fixed ? 'fixed' : 'moving',
    save: async (next) => {
      const s = await saveFixedCamera(videoId, next);
      setFixed(s.fixed_camera ?? false);
    },
    reload,
  };
}
