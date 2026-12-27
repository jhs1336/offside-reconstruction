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
import {
  DEFAULT_TOLERANCE, getFieldSettings, MAX_COLOURS, MIN_CONTRAST, sampleLineColour, saveFieldSettings, saveFootball, savePitchSize,
  type FieldSettings, type FootballStandard,
} from '../../calibration/field-settings-api';
import { useAutomaticCalibration } from '../../calibration/use-automatic-calibration';
import { useCalibrationFit } from '../../calibration/use-calibration-fit';
import { cameraSide, scenePitch } from '../../scene/incident-scene';
import { distortPixel } from '../../scene/virtual-camera';
import type { IncidentRecord } from '../../video/incidents-api';
import { messageOf } from '../format';
import { cornersOf, groundMap, lineUnder, markingsOf, otherLines, targetAt, toPath, traceOf, type Corner, type GroundMap, type Marking, type P2, type Target } from '../pitch';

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
  /** The user can see whether it is right. */
  readonly confirmable: boolean;
  readonly warnings: readonly string[];
  /** Drawn lines and points the fit could not follow. */
  readonly missed: ReadonlySet<string>;
  /** How far the fit is from each drawn line and point, px. */
  readonly off: ReadonlyMap<string, Off>;
}
export interface Off {
  readonly px: number;
  /** And how far the others alone would put it: a large one is the odd one out. */
  readonly alone: number | null;
}
/** One end of something drawn (a corner has only `from`). */
export interface End {
  readonly n: number;
  readonly end: 'from' | 'to';
}
/** A corner of the pitch, and where the fit has it in the frame (null: out of sight). */
export interface SeenCorner extends Corner {
  readonly px: P2 | null;
}
/** Points and lines fix the pitch from this many on, when they are not all in one direction. */
export const ENOUGH = 4;
const STEPS_BACK = 60;

const round = ([x, y]: P2): P2 => [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
/** A corner of a goal in the frame: only the camera places what is off the ground. */
function aboveGround(p: readonly (readonly number[])[], lensK: number, c: Corner, width: number, height: number): P2 | null {
  const [u, v, w] = p.map((r) => r[0] * c.at[0] + r[1] * c.up + r[2] * c.at[1] + r[3]);
  return w > 0 ? distortPixel([u / w, v / w], { focal: 1, cx: width / 2, cy: height / 2, width, height, lensK }) : null;
}

const NOTHING: readonly Drawn[] = [];
const drawnOf = (r: CalibrationRecord | null): readonly Drawn[] =>
  r === null
    ? NOTHING
    : [
        ...(r.lines ?? []).map((l, i): Drawn => ({ n: i + 1, kind: 'line', is: l.line_id, from: [l.u1, l.v1], to: [l.u2, l.v2] })),
        ...r.points.map((p, i): Drawn => ({ n: 1000 + i, kind: 'point', is: p.landmark_id, from: [p.u, p.v], to: [p.u, p.v] })),
      ];

type Residuals = {
  readonly points: readonly { readonly landmark_id: string; readonly image_error_px: number | null; readonly leave_one_out_px?: number | null }[];
  readonly lines: readonly { readonly line_id: string; readonly image_error_px: number | null; readonly leave_one_out_px?: number | null }[];
};
const offOf = ({ points, lines }: Residuals): ReadonlyMap<string, Off> =>
  new Map([...points.map((p) => [p.landmark_id, p] as const), ...lines.map((l) => [l.line_id, l] as const)].flatMap(([id, r]) => (r.image_error_px === null ? [] : [[id, { px: r.image_error_px, alone: r.leave_one_out_px ?? null }] as const])));

/** What a fit by hand left out. */
const leftOut = (f: Pick<ManualCalibration, 'residuals' | 'line_residuals'> | null): ReadonlySet<string> =>
  new Set([...(f?.line_residuals ?? []).filter((x) => !x.inlier).map((x) => x.line_id), ...(f?.residuals ?? []).filter((x) => !x.inlier).map((x) => x.landmark_id)]);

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
/** Next to no lines can sit on the paint with the rest far off: that takes another line, not a look. */
const byEye = (a: Pick<AutomaticCalibration, 'hypothesis' | 'quality' | 'corrections' | 'line_corrections'>) =>
  a.hypothesis === 'track' || a.corrections.length > 0 || (a.line_corrections ?? []).length > 0 || (a.quality?.markings_seen ?? 3) >= 3;
/** So with marks by hand that only just fix it, or that contradict each other. */
const byEyeByHand = (rating: string | undefined) => rating !== 'unchecked' && rating !== 'poor';
/** The backend started a second fit from the frames around, and this frame's lines still fitted the first one better. */
const triedAround = (warnings: readonly string[]) => warnings.some((w) => w.startsWith('The camera track was tried'));
function manualVerdict(rating: string | undefined, missed = 0): Verdict {
  if (missed > 0 && rating !== 'poor') return { tone: 'warn', title: missed === 1 ? 'One does not agree' : `${missed} do not agree`, text: `The rest fits without ${missed === 1 ? 'it. Look at where it is, and which line or corner it was taken for.' : 'them. Look at where they are, and which lines or corners they were taken for.'}` };
  switch (rating) {
    case 'good':
      return { tone: 'ok', title: 'Fits what you drew', text: 'Check that the blue lines also sit on the painted ones you did not draw.' };
    case 'fair':
      return { tone: 'warn', title: 'Check the lines', text: 'The fit is a little off some of what you drew.' };
    case 'poor':
      return { tone: 'bad', title: 'Probably off', text: 'Something you drew does not agree with the rest. Check which line each one is.' };
    default:
      return { tone: 'warn', title: 'Draw one more to check it', text: 'Four lines or corners always fit exactly, so nothing says whether they are right. Without one more, the answer gives no verdict.' };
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
  /** Goes up to ask again for what failed. */
  const [goes, setGoes] = useState(0);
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
  }, [active, standard, goes]);

  // What is being tried: as saved, until something changes.
  const [mode, setModeOnly] = useState<PitchMode>('automatic');
  const [drawn, setDrawn] = useState<readonly Drawn[]>(NOTHING);
  const [swapEnds, setSwapEnds] = useState(false);
  const [edited, setEdited] = useState(false);
  /** The one drawn thing being named or changed. */
  const [picked, setPicked] = useState<number | null>(null);
  const next = useRef(2000);
  // What was drawn before each change, to go back to and forward again.
  const [past, setPast] = useState<readonly (readonly Drawn[])[]>([]);
  const [future, setFuture] = useState<readonly (readonly Drawn[])[]>([]);
  const adopt = useCallback((r: CalibrationRecord | null) => {
    setModeOnly(r?.method === 'manual_correspondences' ? 'manual' : 'automatic');
    setDrawn(drawnOf(r));
    setSwapEnds(r?.automatic?.ends === 'swapped_by_user');
    setEdited(false);
    setPicked(null);
    setPast([]);
    setFuture([]);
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
  const refresh = JSON.stringify([settings?.line_colours, settings?.pitch_length, settings?.pitch_width, standard, around.madeAt, goes]);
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
        verdict: a ? automaticVerdict(a.confidence, stored.validation, a.hypothesis, triedAround(a.warnings)) : manualVerdict(stored.fit?.quality?.rating, leftOut(stored.fit).size),
        confirmable: a != null ? byEye(a) : byEyeByHand(stored.fit?.quality?.rating),
        warnings: a?.warnings ?? stored.fit?.warnings ?? [],
        missed: a ? new Set([...(a.line_corrections ?? []).filter((c) => !c.followed).map((c) => c.line_id), ...a.corrections.filter((c) => !c.followed).map((c) => c.landmark_id)]) : leftOut(stored.fit),
        off: offOf({ points: a?.corrections ?? stored.fit?.residuals ?? [], lines: a?.line_corrections ?? stored.fit?.line_residuals ?? [] }),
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
        confirmable: byEye(r),
        warnings: r.warnings,
        missed: new Set([...(r.line_corrections ?? []).filter((c) => !c.followed).map((c) => c.line_id), ...r.corrections.filter((c) => !c.followed).map((c) => c.landmark_id)]),
        off: offOf({ points: r.corrections, lines: r.line_corrections ?? [] }),
      });
    }
    const f = manual.fit;
    const dimensions = f?.dimensions ?? template?.dimensions ?? null;
    if (f?.status !== 'ok' || dimensions === null) return null;
    const missed = leftOut(f);
    return make(f.homography_pitch_to_image, f.homography_image_to_pitch, 0, {
      dimensions,
      found: foundIn(f.validation),
      camera: f.camera ?? null,
      size: manualSize(f, dimensions),
      verdict: manualVerdict(f.quality?.rating, missed.size),
      confirmable: byEyeByHand(f.quality?.rating),
      warnings: f.warnings,
      missed,
      off: offOf({ points: f.residuals, lines: f.line_residuals ?? [] }),
    });
  }, [trying, stored, effective, auto.result, manual.fit, template, width, height]);

  const dimensions = fit?.dimensions ?? template?.dimensions ?? null;
  const side = dimensions === null ? 1 : cameraSide(fit?.camera?.pose?.position_m[2] ?? null, scenePitch(dimensions));
  const markings = useMemo<readonly Marking[]>(() => (dimensions === null ? [] : markingsOf(scenePitch(dimensions), side)), [dimensions, side]);

  const extra = useMemo<readonly Marking[]>(() => (template === null || dimensions === null ? [] : otherLines(template, dimensions, markings)), [template, dimensions, markings]);
  /** Everything that can be marked, by its place on the pitch and in the frame. */
  const corners = useMemo<readonly SeenCorner[]>(() => {
    if (template === null || dimensions === null) return [];
    const matrix = fit?.camera?.projection_matrix ?? null;
    return cornersOf(template, dimensions, side).map((c) => {
      const p = fit === null ? null : c.up === 0 ? fit.map.toFrame(c.at[0], c.at[1]) : matrix === null ? null : aboveGround(matrix, fit.camera?.lens?.k ?? 0, c, width, height);
      return { ...c, px: p !== null && p[0] >= 0 && p[1] >= 0 && p[0] <= width && p[1] <= height ? p : null };
    });
  }, [template, dimensions, side, fit, width, height]);
  const traces = useMemo(() => (fit === null ? [] : markings.map((m) => ({ id: m.id, straight: m.straight, points: traceOf(fit.map, m.points) }))), [fit, markings]);
  const nameOf = useMemo(() => new Map([...markings, ...extra, ...corners].map((m) => [m.id, m.name])), [markings, extra, corners]);
  /** What a drawn line or corner can be, in words. */
  const choices = useMemo(
    () => ({
      line: (template?.lines ?? []).map((l) => [l.id, nameOf.get(l.id) ?? l.name] as const),
      point: corners.map((c) => [c.id, c.name] as const),
    }),
    [template, corners, nameOf],
  );

  /** One step to go back to: once for each change, however long a drag takes. */
  const remember = () => {
    setPast([...past.slice(-STEPS_BACK), drawn]);
    setFuture([]);
  };
  const change = (to: readonly Drawn[]) => {
    remember();
    setDrawn(to);
    setEdited(true);
  };
  const step = (from: typeof past, take: typeof setPast, give: typeof setFuture) => {
    const to = from.at(-1);
    if (to === undefined) return;
    take(from.slice(0, -1));
    give((all) => [...all, drawn]);
    setDrawn(to);
    setPicked(null);
    setEdited(true);
  };
  /** Something drawn on the frame; `as`: what it is, when that was chosen first. Gives what it was taken for. */
  const add = (kind: Drawn['kind'], from: P2, to: P2, as?: string): Drawn => {
    let is: string | null = as ?? null;
    if (is === null && fit !== null && kind === 'line') is = lineUnder(fit.map, markings, from, to);
    else if (is === null && kind === 'point') is = targetAt(from, width * 0.08, corners.map((c) => ({ id: c.id, at: c.px })), [])?.id ?? null;
    // Drawing over the same painted line again replaces the first drawing, in its place.
    const before = is === null ? undefined : drawn.find((d) => d.is === is);
    const made: Drawn = { n: before?.n ?? next.current++, kind, is, from: round(from), to: round(to) };
    change(before ? drawn.map((d) => (d === before ? made : d)) : [...drawn, made]);
    setPicked(made.n);
    return made;
  };
  /** Move one end, or without one the whole of it. A drag says `first` once: that is one step to go back. */
  const move = (n: number, end: End['end'] | null, by: (at: P2) => P2, first = true) => {
    if (first) remember();
    setDrawn((all) => all.map((d) => (d.n !== n ? d : { ...d, from: d.kind === 'point' || end !== 'to' ? round(by(d.from)) : d.from, to: d.kind === 'point' || end !== 'from' ? round(by(d.to)) : d.to })));
    setEdited(true);
  };
  const isDrawn = (id: string) => drawn.some((d) => d.is === id);
  /**
   * What to place after `id`, so that a box can be gone round without
   * choosing each time: the next of its group, in sight where that is known.
   * A correction stands alone.
   */
  const after = (kind: Drawn['kind'], id: string, skipped = false): string | null => {
    if (effective === 'automatic' && !skipped) return null;
    const lineSeen = (l: string) => traces.length === 0 || (traces.find((t) => t.id === l)?.points.some((p) => p !== null) ?? true);
    const all: readonly { readonly id: string; readonly group: string; readonly seen: boolean }[] =
      kind === 'line' ? (template?.lines ?? []).map((l) => ({ id: l.id, group: l.group, seen: lineSeen(l.id) })) : corners.map((c) => ({ id: c.id, group: c.group, seen: fit === null || c.px !== null }));
    const group = all.filter((x) => x.group === all.find((y) => y.id === id)?.group);
    const from = group.findIndex((x) => x.id === id);
    return [...group.slice(from + 1), ...group.slice(0, Math.max(0, from))].find((x) => x.seen && x.id !== id && !isDrawn(x.id))?.id ?? null;
  };
  /** The end of something drawn at a spot: the one to take hold of. */
  const endAt = (at: P2, reach: number): End | null => {
    const ends = drawn.flatMap((d) => [{ n: d.n, end: 'from' as const, at: d.from }, ...(d.kind === 'line' ? [{ n: d.n, end: 'to' as const, at: d.to }] : [])]);
    const best = ends.map((e) => ({ ...e, far: Math.hypot(e.at[0] - at[0], e.at[1] - at[1]) })).filter((e) => e.far <= reach).sort((x, y) => x.far - y.far || Number(y.n === picked) - Number(x.n === picked))[0];
    return best ? { n: best.n, end: best.end } : null;
  };
  /** The place that would steady the fit most: the corner in sight that is farthest from everything drawn. */
  const best = useMemo<SeenCorner | null>(() => {
    if (fit === null || effective !== 'manual' || drawn.length === 0) return null;
    const used = new Set(drawn.map((d) => d.is));
    const far = (p: P2) => Math.min(...drawn.map((d) => toPath(p, [d.from, d.to])));
    const edge = width * 0.02;
    const [first] = corners
      .filter((c) => c.up === 0 && !used.has(c.id) && c.px !== null && c.px[0] > edge && c.px[0] < width - edge && c.px[1] > edge && c.px[1] < height - edge)
      .map((c) => ({ c, far: far(c.px!) }))
      .sort((x, y) => y.far - x.far);
    return first !== undefined && first.far > width * 0.12 ? first.c : null;
  }, [fit, effective, drawn, corners, width, height]);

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
    move,
    after,
    endAt,
    corners,
    /** Lines of an American football field, on the map only. */
    extra,
    traces,
    best,
    nameOf: (id: string) => nameOf.get(id) ?? 'something',
    isDrawn,
    /** What of the pitch the fit has at a spot in the frame, and what was drawn there. */
    targetAt: (at: P2, reach: number): Target | null => targetAt(at, reach, corners.map((c) => ({ id: c.id, at: isDrawn(c.id) ? null : c.px })), traces),
    drawnAt: (at: P2, reach: number): number | null => drawn.find((d) => toPath(at, [d.from, d.to]) <= reach)?.n ?? null,
    undo: past.length > 0 ? () => step(past, setPast, setFuture) : null,
    redo: future.length > 0 ? () => step(future, setFuture, setPast) : null,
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
    /** The backend's whole answer about what is being tried (null: the saved one stands). */
    tried: !trying ? null : effective === 'automatic' ? auto.result : manual.fit,
    /** This frame alone leaves some doubt: the frames around it are being looked at. */
    lookingAround: weak && around.running,
    /** Not there yet: the first fit, or a better one, is on its way. */
    fitting: active && (settings === null || pending || (weak && around.running) || (lookAround && looked !== lookingFor)),
    /** Fit the saved one again, as something that helps it is known now. */
    fitAgain: () => setEdited(true),
    error: error ?? (trying ? (effective === 'automatic' ? auto.error : manual.error) : null),
    tryAgain: () => {
      setError(null);
      setGoes((n) => n + 1);
    },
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
