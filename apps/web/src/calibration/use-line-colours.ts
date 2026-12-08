import { useCallback, useEffect, useState } from 'react';
import {
  DEFAULT_TOLERANCE,
  getFieldSettings,
  MAX_COLOURS,
  saveFieldSettings,
  type LineColourFilter,
} from './field-settings-api';

/** The colour choice being edited, before it is saved. */
export interface LineColourDraft {
  /** Off: the detectors use every line, as recorded. */
  readonly enabled: boolean;
  readonly colours: readonly string[];
  readonly tolerance: number;
}

export interface LineColoursState {
  /** False until the video's settings have been read (or failed to be). */
  readonly loaded: boolean;
  /** What the detectors use now: the saved choice. */
  readonly saved: LineColourFilter | null;
  readonly draft: LineColourDraft;
  /** The draft as a filter, or null when it is off or has no colours. */
  readonly draftFilter: LineColourFilter | null;
  readonly dirty: boolean;
  readonly saving: boolean;
  readonly error: string | null;
  readonly message: string | null;
  readonly setEnabled: (enabled: boolean) => void;
  readonly addColour: (colour: string) => void;
  readonly removeColour: (colour: string) => void;
  readonly setTolerance: (tolerance: number) => void;
  readonly save: () => void;
  readonly revert: () => void;
}

const draftOf = (filter: LineColourFilter | null): LineColourDraft =>
  filter === null
    ? { enabled: false, colours: [], tolerance: DEFAULT_TOLERANCE }
    : { enabled: true, colours: filter.colours, tolerance: filter.tolerance };

const filterOf = (draft: LineColourDraft): LineColourFilter | null =>
  draft.enabled && draft.colours.length > 0 ? { colours: draft.colours, tolerance: draft.tolerance } : null;

const sameFilter = (a: LineColourFilter | null, b: LineColourFilter | null) =>
  a === b ||
  (a !== null &&
    b !== null &&
    a.tolerance === b.tolerance &&
    a.colours.length === b.colours.length &&
    a.colours.every((c, i) => c === b.colours[i]));

/**
 * The line colours saved for a video, and a draft of them to edit and
 * save. Reading the settings can fail (an older backend): the choice then
 * starts off, and saving reports the error.
 */
export function useLineColours(videoId: string): LineColoursState {
  const [loaded, setLoaded] = useState(false);
  const [saved, setSaved] = useState<LineColourFilter | null>(null);
  const [draft, setDraft] = useState<LineColourDraft>(draftOf(null));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getFieldSettings(videoId, controller.signal).then(
      (settings) => {
        setSaved(settings.line_colours);
        setDraft(draftOf(settings.line_colours));
        setLoaded(true);
      },
      () => {
        if (!controller.signal.aborted) setLoaded(true);
      },
    );
    return () => controller.abort();
  }, [videoId]);

  const edit = useCallback((change: (d: LineColourDraft) => LineColourDraft) => {
    setDraft(change);
    setMessage(null);
    setError(null);
  }, []);

  const draftFilter = filterOf(draft);
  const save = () => {
    setSaving(true);
    setError(null);
    saveFieldSettings(videoId, draftFilter).then(
      (settings) => {
        setSaved(settings.line_colours);
        setDraft(draftOf(settings.line_colours));
        setMessage(
          settings.line_colours === null
            ? 'Saved: the detectors use every line again.'
            : 'Saved for this video: calibration now uses only these colours.',
        );
        setSaving(false);
      },
      (err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
        setSaving(false);
      },
    );
  };

  return {
    loaded,
    saved,
    draft,
    draftFilter,
    dirty: !sameFilter(draftFilter, saved),
    saving,
    error,
    message,
    setEnabled: (enabled) => edit((d) => ({ ...d, enabled })),
    addColour: (colour) =>
      edit((d) =>
        d.colours.includes(colour) || d.colours.length >= MAX_COLOURS
          ? { ...d, enabled: true }
          : { ...d, enabled: true, colours: [...d.colours, colour] },
      ),
    removeColour: (colour) => edit((d) => ({ ...d, colours: d.colours.filter((c) => c !== colour) })),
    setTolerance: (tolerance) => edit((d) => ({ ...d, tolerance })),
    save,
    revert: () => edit(() => draftOf(saved)),
  };
}
