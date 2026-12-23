/** The Pitch step, measured: whether the calibration may be accepted and why, how far off it is and against what, and the camera behind it. */
import { useEffect, useState } from 'react';
import { calibrationDebugUrl, getPitchTemplate, type AutomaticCalibration, type CameraModel, type ManualCalibration, type ResidualStats, type ValidationCheck } from '../../../calibration/calibration-api';
import { DEFAULT_TOLERANCE, lineColourPreviewUrl, MAX_TOLERANCE, MIN_TOLERANCE, saveFieldSettings, getFieldSettings } from '../../../calibration/field-settings-api';
import { Alert, Button, Check, Facts, Fold, Section, Select, Working } from '../../ui/controls';
import { reloadApp } from '../door';
import { at, num, pct, px, words, within } from '../format';
import type { StepProps } from '../IncidentTools';
import { setDev, useDev } from '../store';
import { Column, Columns, Notes, Problem, Raw, Table } from '../ui';
import { useAct, useRead } from '../use-read';

const isAutomatic = (c: AutomaticCalibration | ManualCalibration): c is AutomaticCalibration => 'confidence' in c;
const DECISION = { accepted: ['ok', 'Accepted'], needs_review: ['warn', 'Needs a look'], failed: ['bad', 'No calibration'] } as const;
const EVIDENCE = { network_and_classical: 'the detected paint, and the landmarks the network found', classical: 'the detected paint', clicks_only: 'what was clicked, only' } as const;
const FOCAL = { measured: 'measured', prior: 'a usual value: too little perspective to measure', given: 'given' } as const;

function checkValue(c: ValidationCheck): string {
  const show = (v: number | null) => (c.id.startsWith('min_') ? pct(v) : px(v));
  return `${show(c.value)}, ${c.kind === 'max' ? 'at most' : 'at least'} ${show(c.threshold)}`;
}

function Camera({ camera: c }: { readonly camera: CameraModel | null }) {
  if (c === null) return <Section title="Camera"><p className="note">None was recovered.</p></Section>;
  const { intrinsics: i, pose: p, uncertainty: u, quality: q } = c;
  if (c.status !== 'ok' || !i || !p || !u || !q) return <Section title="Camera"><Notes of={c.warnings} /></Section>;
  const [sx, sy, sz] = u.position_m;
  return (
    <>
      <Section title="Camera" aside={<span className="note">{q.rating}</span>}>
        <Facts rows={[
          ['Focal length', `${i.focal_px.toFixed(0)} px ±${pct(u.focal_relative, 1)}`],
          ['Its source', `${c.focal_source ? FOCAL[c.focal_source] : '–'}, from ${c.focal_start ?? '–'}`],
          ['Field of view', `${i.fov_deg[0].toFixed(1)}° by ${i.fov_deg[1].toFixed(1)}° ±${u.fov_deg.toFixed(1)}`],
          ['Along the pitch', `${p.position_m[0].toFixed(2)} ±${sx.toFixed(2)} m`],
          ['Height', `${p.position_m[1].toFixed(2)} ±${sy.toFixed(2)} m`],
          ['Across it', `${p.position_m[2].toFixed(2)} ±${sz.toFixed(2)} m`],
          ['Position from', c.position_source === 'other_frames' ? 'other frames of the video' : 'this frame'],
          ['Pan', `${p.pan_deg.toFixed(2)}° ±${u.pan_deg.toFixed(2)}`],
          ['Tilt', `${p.tilt_deg.toFixed(2)}° ±${u.tilt_deg.toFixed(2)}`],
          ['Roll', `${p.roll_deg.toFixed(2)}° ±${u.roll_deg.toFixed(2)}`],
          ['Lens', c.lens === null || c.lens.k === 0 ? 'straight' : `k ${c.lens.k.toFixed(4)}`],
          ['Ground off by', `${px(u.ground_px)} (90%)`],
          ['A head off by', `${px(u.height_px)} from its feet`],
          ['Ground lines', `${px(q.ground_rms_px)} RMS`],
          ['Goal frame', `${px(q.goal_rms_px)} RMS`],
          ['Against the ground fit', px(q.homography_agreement_px)],
        ]} />
      </Section>
      <Fold title="What it assumes"><ul>{c.assumptions.map((a) => <li key={a} className="note">{a}</li>)}</ul></Fold>
      {Object.keys(c.focal_candidates).length > 0 ? <Fold title="Focal lengths tried"><Facts rows={Object.entries(c.focal_candidates).map(([k, v]) => [words(k), px(v, 0)] as const)} /></Fold> : null}
    </>
  );
}

/** Which colours of paint count, and how near to them: what the app keeps at its default. */
function Colours({ incidentId, videoId }: { readonly incidentId: string; readonly videoId: string | null }) {
  const settings = useRead(videoId, (signal) => getFieldSettings(videoId!, signal));
  const [typed, setTyped] = useState<number | null>(null);
  const preview = useDev((s) => s.preview);
  // The footage is itself again once this is left.
  useEffect(() => () => setDev({ preview: null }), []);
  const { busy, error, act } = useAct();
  const colours = settings.data?.line_colours?.colours ?? [];
  const tolerance = typed ?? settings.data?.line_colours?.tolerance ?? DEFAULT_TOLERANCE;
  const show = (on: boolean, t = tolerance) => setDev({ preview: on ? lineColourPreviewUrl(incidentId, { colours, tolerance: t }) : null });
  return (
    <Section title="Line colours">
      {colours.length === 0 ? <p className="note">Every colour of paint counts. Pick one under This pitch to leave the others out.</p> : (
        <>
          <p>{colours.map((c) => <span key={c}><i className="dev-swatch" style={{ background: c }} /><code>{c}</code> </span>)}</p>
          <label className="dev-range">
            <span>How far a pixel may be from them</span><output>{tolerance}</output>
            <input type="range" min={MIN_TOLERANCE} max={MAX_TOLERANCE} step={1} value={tolerance} aria-label="How far a pixel may be from a line colour" onChange={(e) => { setTyped(Number(e.target.value)); if (preview !== null) show(true, Number(e.target.value)); }} />
          </label>
          <Check label="Show what the detectors keep" on={preview !== null} onChange={(on) => show(on)} />
          <div className="actions"><Button disabled={typed === null || busy !== null || videoId === null} onClick={() => void act('colours', async () => {
            await saveFieldSettings(videoId!, { colours, tolerance });
            reloadApp();
          })}>Save for this video</Button></div>
        </>
      )}
      <Problem text={error ?? settings.error} />
    </Section>
  );
}

/** Places no two lines meet at, such as the end of the penalty arc. The app leaves them out, as they make most fits worse. */
function ByEye({ work }: { readonly work: StepProps['work'] }) {
  const template = useRead('pitch template', (signal) => getPitchTemplate(signal));
  const [id, setId] = useState('');
  const picking = useDev((s) => s.picking === 'point');
  const point = useDev((s) => s.point);
  const { add } = work.pitch;
  useEffect(() => () => setDev({ picking: null, point: null }), []);
  useEffect(() => {
    if (!picking || point === null || id === '') return;
    setDev({ picking: null, point: null });
    add('point', point, point, id);
  }, [picking, point, id, add]);
  return (
    <Section title="Landmarks judged by eye">
      <Select label="Landmark judged by eye" value={id} onChange={setId} options={[['', 'Choose one'], ...(template.data?.landmarks ?? []).filter((l) => l.approximate).map((l) => [l.id, l.name] as const)]} />
      <div className="actions">{picking ? <Button kind="quiet" onClick={() => setDev({ picking: null })}>Cancel</Button> : <Button disabled={id === ''} onClick={() => setDev({ picking: 'point', point: null })}>Place it on the footage</Button>}</div>
      <p className="note">{picking ? 'Click where it is.' : 'The app leaves these out, as they make most fits worse.'}</p>
      <Problem text={template.error} />
    </Section>
  );
}

export function PitchStep({ work, reads: { saved } }: StepProps) {
  const { check } = saved;
  const v = check?.validation ?? null;
  const a = v?.acceptance ?? null;
  const auto = check !== null && isAutomatic(check) ? check : null;
  const hand = check !== null && !isAutomatic(check) ? check : null;
  const stats: readonly (readonly [string, ResidualStats | undefined, string])[] = [
    ['Landmarks found', v?.landmark_stats, ''], ['Paint, to its own line', v?.line_stats, 'Paint whose line is known'], ['Paint, to any line', v?.any_line_stats, 'Everything detected, to the nearest line'], ['What was drawn', v?.click_stats, ''],
  ];
  const r = a?.reliability ?? null;
  const videoId = work.incident?.video.video_id ?? null;
  const extra = work.calibration ? <a className="button" href={calibrationDebugUrl(work.id, work.calibration.updated_at)} target="_blank" rel="noreferrer">Open the debug picture</a> : null;
  if (check === null) {
    return (
      <Columns>
        <Column><Section title="The calibration">{saved.checking || work.pitch.pending ? <Working label="Working it out again, to see what it was checked against" /> : <p className="note">There is none yet.</p>}<Problem text={saved.checkError} /></Section></Column>
        <Column><Colours incidentId={work.id} videoId={videoId} /></Column>
      </Columns>
    );
  }
  return (
    <Columns>
      <Column>
        <Section title={work.pitch.unsaved ? 'As it is being tried' : 'As it is saved'}>
          {a !== null ? (
            <Alert tone={DECISION[a.decision][0]} title={DECISION[a.decision][1]}>
              <p>{a.basis === 'user' ? 'Somebody drew on it, so this only advises. ' : ''}{r ? `On ${r.frames.toLocaleString()} test frames, ${pct(r.wrong_rate, 1)} of those decided like this were wrong (${pct(r.wrong_rate_low, 1)} to ${pct(r.wrong_rate_high, 1)}).` : ''}</p>
            </Alert>
          ) : null}
          <Notes of={a?.reasons} />
          <Table label="Checks" rows={a?.checks ?? []} keyOf={(c) => c.id} none="It was not checked." columns={[
            { head: 'Check', long: true, cell: (c) => c.label },
            { head: 'Value', right: true, cell: (c) => <span className={c.passed ? 'dev-good' : 'dev-bad'}>{checkValue(c)}</span> },
          ]} />
          <div className="actions">{extra}</div>
        </Section>
      </Column>
      <Column wide={2}>
        <Section title="How far off, in pixels">
          <Table label="How far off" rows={stats.filter((s) => s[1]?.count)} keyOf={(s) => s[0]} none="Nothing to compare it with." columns={[
            { head: 'Against', cell: (s) => <span data-tip={s[2] || undefined}>{s[0]}</span> },
            { head: 'Points', right: true, cell: (s) => s[1]!.count },
            { head: 'RMS', right: true, cell: (s) => num(s[1]!.rms_px, 1) },
            { head: 'Median', right: true, cell: (s) => num(s[1]!.median_px, 1) },
            { head: '90%', right: true, cell: (s) => num(s[1]!.p90_px, 1) },
            { head: 'Most', right: true, cell: (s) => num(s[1]!.max_px, 1) },
          ]} />
          {v !== null ? (
            <Facts rows={[
              ['Checked against', EVIDENCE[v.evidence]],
              ['Paint on a line', `${pct(v.explained_share)} within ${px(v.explained_px)}`],
              ['Lines with paint on them', pct(v.predicted_coverage)],
              ['The fit could move', `${px(v.uncertainty_p90_px)} (90% of what is seen)`],
            ]} />
          ) : null}
        </Section>
        <Section title="By line">
          <Table label="By line" rows={v?.lines ?? []} keyOf={(l) => l.class_id} columns={[
            { head: 'Line', cell: (l) => work.pitch.nameOf(l.class_id) },
            { head: 'Points', right: true, cell: (l) => l.stats.count },
            { head: 'Median', right: true, cell: (l) => num(l.stats.median_px, 1) },
            { head: '90%', right: true, cell: (l) => num(l.stats.p90_px, 1) },
          ]} />
        </Section>
        <Section title="By landmark">
          <Table label="By landmark" rows={[...(v?.landmarks ?? [])].sort((p, q) => (q.error_px ?? 0) - (p.error_px ?? 0))} keyOf={(l) => `${l.source} ${l.landmark_id}`} columns={[
            { head: 'Landmark', cell: (l) => words(l.landmark_id) },
            { head: 'From', cell: (l) => (l.source === 'click' ? 'drawn' : `network, ${pct(l.confidence)}`) },
            { head: 'Off', right: true, cell: (l) => num(l.error_px, 1) },
            { head: 'x, y, z', right: true, cell: (l) => at([l.x, l.y, l.z]) },
          ]} />
        </Section>
      </Column>
      <Column><Camera camera={check.camera ?? null} /></Column>
      <Column>
        {auto !== null ? (
          <Section title="How it was fitted">
            <Facts rows={[
              ['Confidence', auto.confidence ?? '–'], ['Started from', auto.hypothesis === 'track' ? 'the camera track' : (auto.hypothesis ?? '–')], ['Lines named by', auto.names_from ?? '–'], ['Ends', words(auto.ends ?? '–')],
              ['Points used', auto.quality?.support_points ?? '–'], ['Lines seen', auto.quality?.markings_seen ?? '–'], ['Fit', `${px(auto.quality?.residual_rms_px)} RMS`], ['Could move', `${px(auto.quality?.uncertainty_p90_px)}, at most ${px(auto.quality?.uncertainty_max_px)}`],
              ['Network agrees', `${pct(auto.quality?.keypoint_agreement)} of landmarks, ${pct(auto.quality?.line_agreement)} of lines`], ['Landmarks against it', auto.quality?.keypoints_contradicting ?? '–'], ['Axes off square', num(auto.quality?.axis_angle_error_deg, 2, '°')],
              ['Lens', `k ${auto.lens_k.toFixed(4)}`], ['Pitch', `${num(auto.dimensions?.length, 2)} × ${num(auto.dimensions?.width, 2)} m, ${auto.dimensions_measured ? 'measured' : 'standard'}`], ['Model', auto.model],
            ]} />
            <h3>Time</h3>
            <Facts rows={Object.entries(auto.timings_ms).map(([k, t]) => [words(k), `${Math.round(t)} ms`] as const)} />
          </Section>
        ) : null}
        {hand?.quality ? (
          <Section title="How it was fitted">
            <Facts rows={[
              ['Rating', hand.quality.rating], ['Method', words(hand.method ?? '–')], ['Points kept', `${hand.quality.inlier_count} of ${hand.quality.point_count}`], ['Lines kept', `${hand.quality.line_inlier_count ?? 0} of ${hand.quality.line_count ?? 0}`],
              ['In the frame', `${px(hand.quality.rms_image_px)} RMS, ${px(hand.quality.max_image_px)} at most`], ['On the pitch', `${num(hand.quality.rms_pitch_m, 2)} m RMS, ${num(hand.quality.max_pitch_m, 2)} m at most`], ['Left out from', px(hand.quality.outlier_threshold_px)],
              ['Covers', `${pct(hand.quality.coverage)} of the frame`], ['Could move', px(hand.quality.spread_px)],
              ['Length', `${num(hand.size?.length_m, 2)}${within(hand.size?.length_sd_m)} m, ${hand.size?.length_fixed ? 'entered' : hand.size?.length_measured ? 'measured' : 'assumed'}`], ['Width', `${num(hand.size?.width_m, 2)}${within(hand.size?.width_sd_m)} m, ${hand.size?.width_fixed ? 'entered' : hand.size?.width_measured ? 'measured' : 'assumed'}`],
              hand.football ? ['Football field', `moved ${hand.football.shift_x_m.toFixed(2)}, ${hand.football.shift_z_m.toFixed(2)} m`] : null,
            ]} />
          </Section>
        ) : null}
        <Colours incidentId={work.id} videoId={videoId} />
        <ByEye work={work} />
        <Notes of={[...new Set([...(v?.warnings ?? []), ...check.warnings])]} />
        <Raw title="The whole answer" value={check} />
        <Raw title="The saved record" value={work.calibration} />
      </Column>
    </Columns>
  );
}
