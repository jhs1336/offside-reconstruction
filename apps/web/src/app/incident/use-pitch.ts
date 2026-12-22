/**
 * The Pitch step: the calibration as saved, and everything that can be
 * changed about it. Nothing is worked out again until something changes;
 * then the fit follows every drawn line. It is saved on going on.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  getPitchTemplate, saveCalibration,
  type AutomaticCalibration, type CalibrationLineInput, type CalibrationPointInput, type CalibrationRecord,
  type CalibrationValidation, type CameraModel, type ManualCalibration, type Matrix3, type PitchDimensions, type PitchTemplate,
} from '../../calibration/calibration-api';
import { pickableLandmarks } from '../../calibration/calibration';
import {
  DEFAULT_TOLERANCE, getFieldSettings, MAX_COLOURS, MIN_CONTRAST, sampleLineColour, saveFieldSettings, saveFootball, savePitchSize,
  type FieldSettings, type FootballStandard,
} from '../../calibration/field-settings-api';
import { useAutomaticCalibration } from '../../calibration/use-automatic-calibration';
import { useCalibrationFit } from '../../calibration/use-calibration-fit';
import { cameraSide, scenePitch } from '../../scene/incident-scene';
import type { IncidentRecord } from '../../video/incidents-api';
import { messageOf } from '../format';
import { groundMap, lineUnder, markingsOf, type GroundMap, type Marking, type P2 } from '../pitch';

export type PitchMode = 'automatic' | 'manual';
/** Something the user drew on the frame; `is` null: they have not said what it follows yet. */
export interface Drawn {
  readonly n: number;
  readonly kind: 'line' | 'point';
  readonly is: string | null;
  readonly from: P2;
  readonly to: P2;
}
export interface Verdict {
  readonly tone: 'ok' | 'warn' | 'bad';
  readonly title: string;
  readonly text: string;
}
/** A calibration, saved or being tried, as the screen needs it. */
export interface PitchFit {
  readonly map: GroundMap;
  readonly dimensions: PitchDimensions;
  /** Each marking found in the frame, and how far the fit is from it (typical, px). */
  readonly found: readonly { readonly id: string; readonly px: number | null }[];
  readonly camera: CameraModel | null;
  readonly size: string;
  readonly verdict: Verdict;
  readonly warnings: readonly string[];
  /** Drawn lines and points the fit could not follow. */
  readonly missed: ReadonlySet<string>;
}

const NOTHING: readonly Drawn[] = [];
const drawnOf = (r: CalibrationRecord | null): readonly Drawn[] =>
  r === null
    ? NOTHING
    : [
        ...(r.lines ?? []).map((l, i): Drawn => ({ n: i + 1, kind: 'line', is: l.line_id, from: [l.u1, l.v1], to: [l.u2, l.v2] })),
        ...r.points.map((p, i): Drawn => ({ n: 1000 + i, kind: 'point', is: p.landmark_id, from: [p.u, p.v], to: [p.u, p.v] })),
      ];

const foundIn = (v: CalibrationValidation | null | undefined) => (v?.lines ?? []).map((l) => ({ id: l.class_id, px: l.stats.median_px }));

function automaticVerdict(confidence: AutomaticCalibration['confidence'], v: CalibrationValidation | null | undefined, from?: string | null, tried = false): Verdict {
  if (v?.acceptance.decision === 'accepted' || (v == null && confidence === 'high')) {
    return { tone: 'ok', title: 'Fits well', text: 'Every check passed.' };
  }
  // Its rating is this frame's alone; started from the frames around it, three in four are within 10 px (docs/experiments/track-start.md).
  if (confidence === 'low' && from === 'track') return { tone: 'warn', title: 'Check the lines', text: 'This frame alone left some doubt, so the frames around it were used too. Compare the blue lines with the painted ones.' };
  if (confidence === 'low') return { tone: 'bad', title: 'Probably off', text: `${tried ? 'The frames around it did not settle it either. ' : ''}Draw along the painted lines that the blue ones miss, or place them all by hand.` };
  return { tone: 'warn', title: 'Check the lines', text: 'Compare the blue lines with the painted ones before you go on. Where one is off, draw along the painted line.' };
}
/** The backend started a second fit from the frames around, and this frame's lines still fitted the first one better. */
const triedAround = (warnings: readonly string[]) => warnings.some((w) => w.startsWith('The camera track was tried'));
function manualVerdict(rating: string | undefined): Verdict {
  switch (rating) {
    case 'good':
      return { tone: 'ok', title: 'Fits what you drew', text: 'Check that the blue lines also sit on the painted ones you did not draw.' };
    case 'fair':
      return { tone: 'warn', title: 'Check the lines', text: 'The fit is a little off some of what you drew.' };
    case 'poor':
      return { tone: 'bad', title: 'Probably off', text: 'Something you drew does not agree with the rest. Check which line each one is.' };
    default:
      return { tone: 'warn', title: 'Draw one more to check it', text: 'Four lines or corners always fit exactly, so nothing says whether they are right.' };
  }
}
const metres = (d: PitchDimensions) => `${d.length.toFixed(0)} × ${d.width.toFixed(0)} m`;
function manualSize(fit: Pick<ManualCalibration, 'size'>, d: PitchDimensions): string {
  const s = fit.size;
  if (!s) return metres(d);
  const known = (measured: boolean, fixed: boolean) => (fixed ? 'entered' : measured ? 'measured' : 'assumed');
  const [l, w] = [known(s.length_measured, s.length_fixed), known(s.width_measured, s.width_fixed)];
  return `${metres(d)}, ${l === w ? l : `length ${l}, width ${w}`}`;
}

/** The camera followed through the seconds around the frame, from those frames alone: where one frame leaves the pitch in doubt. */
export interface Around {
  /** The video is open. */
  readonly can: boolean;
  /** When it was followed (null: not yet). */
  readonly madeAt: string | null;
  readonly running: boolean;
  readonly start: () => Promise<void>;
}

export function usePitch(incident: IncidentRecord | null, stored: CalibrationRecord | null | undefined, active: boolean, automaticReady: boolean, onSaved: (record: CalibrationRecord) => void, around: Around) {
  const incidentId = incident?.id ?? '';
  const videoId = incident?.video.video_id ?? null;
  const { width, height } = incident?.frame_image ?? { width: 1280, height: 720 };

  const [template, setTemplate] = useState<PitchTemplate | null>(null);
  const [settings, setSettings] = useState<FieldSettings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const standard = settings?.football?.standard ?? null;
  useEffect(() => {
    if (!active || videoId === null || settings?.video_id === videoId) return;
    const controller = new AbortController();
    getFieldSettings(videoId, controller.signal).then(setSettings, () => {
      // Nothing saved for the video, or an older backend: every line counts and the size is measured.
      if (!controller.signal.aborted) setSettings({ schema_version: 1, video_id: videoId, updated_at: null, line_colours: null });
    });
    return () => controller.abort();
  }, [active, videoId, settings?.video_id]);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    getPitchTemplate(controller.signal, standard).then(setTemplate, (err: unknown) => {
      if (!controller.signal.aborted) setError(messageOf(err));
    });
    return () => controller.abort();
  }, [active, standard]);

  // What is being tried: as saved, until something changes.
  const [mode, setModeOnly] = useState<PitchMode>('automatic');
  const [drawn, setDrawn] = useState<readonly Drawn[]>(NOTHING);
  const [swapEnds, setSwapEnds] = useState(false);
  const [edited, setEdited] = useState(false);
  /** The one drawn thing being named or changed. */
  const [picked, setPicked] = useState<number | null>(null);
  const next = useRef(2000);
  const adopt = useCallback((r: CalibrationRecord | null) => {
    setModeOnly(r?.method === 'manual_correspondences' ? 'manual' : 'automatic');
    setDrawn(drawnOf(r));
    setSwapEnds(r?.automatic?.ends === 'swapped_by_user');
    setEdited(false);
    setPicked(null);
  }, []);
  const [adopted, setAdopted] = useState<CalibrationRecord | null | undefined>(undefined);
  if (stored !== adopted && stored !== undefined) {
    setAdopted(stored);
    adopt(stored);
  }
  // Saved for a size that is not the one now entered for the video.
  const outdated =
    stored?.method === 'automatic' && settings !== null &&
    ((settings.pitch_length != null && settings.pitch_length !== stored.dimensions.length) || (settings.pitch_width != null && settings.pitch_width !== stored.dimensions.width));
  const trying = active && stored !== undefined && settings !== null && (stored === null || edited || outdated);
  const effective: PitchMode = mode === 'automatic' && (!automaticReady || standard !== null) ? 'manual' : mode;

  const lines = useMemo<readonly CalibrationLineInput[]>(
    () => drawn.flatMap((d) => (d.kind === 'line' && d.is !== null ? [{ line_id: d.is, u1: d.from[0], v1: d.from[1], u2: d.to[0], v2: d.to[1] }] : [])),
    [drawn],
  );
  const points = useMemo<readonly CalibrationPointInput[]>(
    () => drawn.flatMap((d) => (d.kind === 'point' && d.is !== null ? [{ landmark_id: d.is, u: d.from[0], v: d.from[1] }] : [])),
    [drawn],
  );
  const named = lines.length + points.length;
  // Fitted again once the frames around it are known: the backend starts a weak fit from them.
  const refresh = JSON.stringify([settings?.line_colours, settings?.pitch_length, settings?.pitch_width, standard, around.madeAt]);
  const auto = useAutomaticCalibration(incidentId, points, trying && effective === 'automatic', swapEnds, refresh, lines);
  const manual = useCalibrationFit(incidentId, width, height, points, trying && effective === 'manual' && named > 0, lines, refresh);
  const pending = trying && (effective === 'automatic' ? auto.pending : named > 0 && manual.pending);
  // This frame alone leaves the pitch in doubt: the camera is followed through the frames around it, once, and the fit starts from there.
  const weak = trying && effective === 'automatic' && !pending && !swapEnds && (auto.result?.status === 'failed' || auto.result?.confidence === 'low');
  const lookAround = weak && around.can && around.madeAt === null && !around.running;
  const [looked, setLooked] = useState<string | null>(null);
  const lookingFor = `${incidentId}|${stored?.updated_at}`;
  const { start: startAround } = around;
  useEffect(() => {
    if (!lookAround || looked === lookingFor) return;
    setLooked(lookingFor);
    void startAround();
  }, [lookAround, looked, lookingFor, startAround]);

  const fit = useMemo<PitchFit | null>(() => {
    const make = (h: Matrix3 | null, inverse: Matrix3 | null, k: number, rest: Omit<PitchFit, 'map'>): PitchFit | null =>
      h === null || inverse === null ? null : { ...rest, map: groundMap(h, inverse, k, width, height) };
    if (!trying) {
      if (!stored) return null;
      const a = stored.automatic;
      return make(stored.homography_pitch_to_image, stored.homography_image_to_pitch, stored.lens_k, {
        dimensions: stored.dimensions,
        found: foundIn(stored.validation).length ? foundIn(stored.validation) : (a?.markings ?? []).map((m) => ({ id: m.class_id, px: m.rms_px })),
        camera: stored.camera ?? a?.camera ?? null,
        size: a ? `${metres(stored.dimensions)}, ${a.dimensions_measured ? 'measured' : 'standard'}` : manualSize(stored.fit ?? {}, stored.dimensions),
        verdict: a ? automaticVerdict(a.confidence, stored.validation, a.hypothesis, triedAround(a.warnings)) : manualVerdict(stored.fit?.quality?.rating),
        warnings: a?.warnings ?? stored.fit?.warnings ?? [],
        missed: new Set(),
      });
    }
    if (effective === 'automatic') {
      const r = auto.result;
      if (r?.status !== 'ok' || r.dimensions === null) return null;
      return make(r.homography_pitch_to_image, r.homography_image_to_pitch, r.lens_k, {
        dimensions: r.dimensions,
        found: foundIn(r.validation).length ? foundIn(r.validation) : r.markings.map((m) => ({ id: m.class_id, px: m.rms_px })),
        camera: r.camera,
        size: `${metres(r.dimensions)}, ${r.dimensions_measured ? 'measured' : 'standard'}`,
        verdict: automaticVerdict(r.confidence, r.validation, r.hypothesis, triedAround(r.warnings)),
        warnings: r.warnings,
        missed: new Set([...(r.line_corrections ?? []).filter((c) => !c.followed).map((c) => c.line_id), ...r.corrections.filter((c) => !c.followed).map((c) => c.landmark_id)]),
      });
    }
    const f = manual.fit;
    const dimensions = f?.dimensions ?? template?.dimensions ?? null;
    if (f?.status !== 'ok' || dimensions === null) return null;
    return make(f.homography_pitch_to_image, f.homography_image_to_pitch, 0, {
      dimensions,
      found: foundIn(f.validation),
      camera: f.camera ?? null,
      size: manualSize(f, dimensions),
      verdict: manualVerdict(f.quality?.rating),
      warnings: f.warnings,
      missed: new Set([...(f.line_residuals ?? []).filter((x) => !x.inlier).map((x) => x.line_id), ...f.residuals.filter((x) => !x.inlier).map((x) => x.landmark_id)]),
    });
  }, [trying, stored, effective, auto.result, manual.fit, template, width, height]);

  const dimensions = fit?.dimensions ?? template?.dimensions ?? null;
  const side = dimensions === null ? 1 : cameraSide(fit?.camera?.pose?.position_m[2] ?? null, scenePitch(dimensions));
  const markings = useMemo<readonly Marking[]>(() => (dimensions === null ? [] : markingsOf(scenePitch(dimensions), side)), [dimensions, side]);

  /** What a drawn line or corner can be, in words. */
  const choices = useMemo(() => {
    const named = new Map(markings.map((m) => [m.id, m.name]));
    return {
      line: (template?.lines ?? []).map((l) => [l.id, named.get(l.id) ?? l.name] as const),
      point: (template === null ? [] : pickableLandmarks(template)).filter((l) => !l.approximate).map((l) => [l.id, l.name] as const),
    };
  }, [template, markings]);

  const change = (to: readonly Drawn[]) => {
    setDrawn(to);
    setEdited(true);
  };
  const add = (kind: Drawn['kind'], from: P2, to: P2) => {
    const round = ([x, y]: P2): P2 => [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
    let is: string | null = null;
    if (fit !== null && kind === 'line') is = lineUnder(fit.map, markings, from, to);
    else if (fit !== null && template !== null) {
      const near = template.landmarks
        .filter((l) => !l.approximate)
        .flatMap((l) => {
          const p = fit.map.toFrame(l.x, l.z);
          return p === null ? [] : [{ id: l.id, px: Math.hypot(p[0] - from[0], p[1] - from[1]) }];
        })
        .sort((a, b) => a.px - b.px)[0];
      is = near && near.px < width * 0.08 ? near.id : null;
    }
    const n = next.current++;
    // Drawing over the same painted line again replaces the first drawing.
    change([...drawn.filter((d) => is === null || d.is !== is), { n, kind, is, from: round(from), to: round(to) }]);
    setPicked(n);
  };

  const [saving, setSaving] = useState(false);
  const saveSettings = async (request: Promise<FieldSettings>) => {
    setSaving(true);
    setError(null);
    try {
      setSettings(await request);
      setEdited(true);
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setSaving(false);
    }
  };
  const colours = settings?.line_colours?.colours ?? [];
  const [sampled, setSampled] = useState<string | null>(null);

  return {
    mode: effective,
    /** Why the lines cannot be found by themselves here (null: they can). */
    byHandOnly: standard !== null ? 'On an American football field the lines are drawn by hand: the yard lines would be taken for the pitch’s.' : automaticReady ? null : 'Finding the lines needs a model that is not installed, so they are drawn by hand.',
    setMode: (to: PitchMode) => {
      if (to === mode) return;
      setModeOnly(to);
      setEdited(true);
    },
    fit,
    /** The pitch's size as fitted, else the usual one. */
    dimensions,
    markings,
    side: side as 1 | -1,
    choices,
    drawn,
    /** Drawn, but not said what it follows: it does not count yet. */
    unnamed: drawn.some((d) => d.is === null),
    picked,
    pick: setPicked,
    add,
    name: (n: number, is: string) => change(drawn.filter((d) => d.n === n || d.is !== is).map((d) => (d.n === n ? { ...d, is } : d))),
    remove: (n: number) => change(drawn.filter((d) => d.n !== n)),
    clear: () => change(NOTHING),
    swapEnds: () => {
      setSwapEnds(!swapEnds);
      setEdited(true);
    },
    settings: {
      loaded: settings !== null,
      busy: saving,
      football: standard,
      setFootball: (s: FootballStandard | null) => videoId !== null && void saveSettings(saveFootball(videoId, s === null ? null : { standard: s })),
      length: settings?.pitch_length ?? null,
      width: settings?.pitch_width ?? null,
      setSize: (length: number | null, w: number | null) => videoId !== null && void saveSettings(savePitchSize(videoId, length, w)),
      colours,
      full: colours.length >= MAX_COLOURS,
      setColours: (to: readonly string[]) =>
        videoId !== null && void saveSettings(saveFieldSettings(videoId, to.length ? { colours: to, tolerance: settings?.line_colours?.tolerance ?? DEFAULT_TOLERANCE } : null)),
      /** Take the colour of the painted line at a click. */
      sample: async (at: P2) => {
        if (videoId === null) return;
        setSampled(null);
        try {
          const s = await sampleLineColour(incidentId, at[0], at[1]);
          if (s.contrast < MIN_CONTRAST) setSampled('That spot is hardly different from the grass. Zoom in and click right on a painted line.');
          else if (!colours.includes(s.colour)) await saveSettings(saveFieldSettings(videoId, { colours: [...colours, s.colour], tolerance: settings?.line_colours?.tolerance ?? DEFAULT_TOLERANCE }));
        } catch (err) {
          setSampled(messageOf(err));
        }
      },
      sampled,
    },
    /** Working out the first fit, or following a change. */
    pending,
    failed: trying && effective === 'automatic' && !pending && auto.result?.status === 'failed',
    /** This frame alone leaves some doubt: the frames around it are being looked at. */
    lookingAround: weak && around.running,
    /** Not there yet: the first fit, or a better one, is on its way. */
    fitting: active && (settings === null || pending || (weak && around.running) || (lookAround && looked !== lookingFor)),
    /** Fit the saved one again, as something that helps it is known now. */
    fitAgain: () => setEdited(true),
    error: error ?? (trying ? (effective === 'automatic' ? auto.error : manual.error) : null),
    unsaved: trying,
    canSave: fit !== null && !pending && !saving && settings !== null,
    saving,
    save: async (): Promise<boolean> => {
      setSaving(true);
      setError(null);
      try {
        const automatic = effective === 'automatic';
        const record = await saveCalibration(incidentId, points, automatic ? 'automatic' : 'manual_correspondences', automatic && swapEnds, lines);
        onSaved(record);
        return true;
      } catch (err) {
        setError(messageOf(err));
        return false;
      } finally {
        setSaving(false);
      }
    },
    revert: stored && edited && !outdated ? () => adopt(stored) : null,
  };
}
export type Pitch = ReturnType<typeof usePitch>;
