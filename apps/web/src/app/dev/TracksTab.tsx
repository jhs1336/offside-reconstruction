/** The camera, the players and the ball through the seconds round the incident: how each was followed, in the frame on screen and in all of them, and putting it right. */
import { useMemo, useState, type MouseEvent } from 'react';
import { CLASS_LABEL } from '../../detection/detection';
import { METHOD_LABEL } from '../../ground/ground-api';
import { changesTeam, membersByKey, resetTrackTeam, setTrackTeam, teamAtFrame, teamLetter, type TeamId } from '../../teams/teams-api';
import { SOURCE_LABEL } from '../../video/ball-track-api';
import { motionText, overallProgress, sourceText, stageText, type CameraTrack, type FrameSource, type KeyframeStatus } from '../../video/camera-track-api';
import { TRACKER_LABEL, type CorrectionScope, type PlayerTrack, type TrackerName } from '../../video/player-tracks-api';
import { plural, sentence } from '../format';
import { stepIndex } from '../incident/steps';
import type { Work } from '../incident/work';
import type { Moment } from '../moment/use-moment';
import { Button, Check, Facts, NumberField, Section, Segments, Select, Setting, Working } from '../ui/controls';
import { BAD, GOOD, QUIET, WARN } from './colours';
import { at, m, num, pct, px, when, words } from './format';
import { groupBy } from './MomentLayers';
import { setDev, useDev } from './store';
import { Column, Columns, Notes, Problem, Raw, Table } from './ui';
import { useAct } from './use-read';
import type { SavedReads } from './use-saved';

const SOURCE: Readonly<Record<FrameSource, string>> = { keyframe: GOOD, tracked: '#58a6ff', extrapolated: WARN, interpolated: BAD };
const KEYFRAME: Readonly<Record<KeyframeStatus, string>> = { used: GOOD, rejected: BAD, unreliable: WARN, failed: QUIET };

/** The examined seconds at a glance: the shots, how each frame's camera was found, the zoom, and the keyframes. */
function Strip({ track, frame, onFrame }: { readonly track: CameraTrack; readonly frame: number; readonly onFrame: (frame: number) => void }) {
  const [first, last] = track.window;
  const span = Math.max(1, last - first + 1);
  const x = (f: number) => f - first;
  const focals = track.frames.map((f) => f.focal_px);
  const [low, high] = [Math.min(...focals), Math.max(...focals)];
  const y = (f: number) => (high - low < 1 ? 38 : 50 - ((f - low) / (high - low)) * 24);
  const pick = (e: MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onFrame(Math.min(last, Math.max(first, first + Math.floor(((e.clientX - r.left) / r.width) * span))));
  };
  return (
    <svg className="dev-strip" viewBox={`0 0 ${span} 66`} preserveAspectRatio="none" role="img" aria-label="The shots, keyframes and zoom through the examined seconds" onClick={pick}>
      {track.shots.map((s) => <rect key={s.first_frame} x={x(s.first_frame)} y={2} width={s.last_frame - s.first_frame + 1} height={9} fill={s.analysed ? '#58606c' : '#33363b'}><title>{s.analysed ? 'The incident’s shot' : 'Another shot, not followed'}: frames {s.first_frame} to {s.last_frame}</title></rect>)}
      {track.frames.map((f) => <rect key={f.index} x={x(f.index)} y={14} width={1.05} height={7} fill={SOURCE[f.source]} />)}
      <polyline points={track.frames.map((f) => `${x(f.index) + 0.5},${y(f.focal_px)}`).join(' ')} fill="none" stroke="#ecedef" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
      {track.keyframes.map((k) => <rect key={k.index} x={x(k.index)} y={56} width={Math.max(1, span / 220)} height={8} fill={KEYFRAME[k.status]}><title>Keyframe {k.index}, {k.status}: {words(k.reason)}</title></rect>)}
      {track.incident_frame !== null ? <rect x={x(track.incident_frame)} y={0} width={Math.max(1, span / 400)} height={66} fill={GOOD} /> : null}
      <rect x={x(frame)} y={0} width={Math.max(1, span / 400)} height={66} fill="#fff" />
    </svg>
  );
}

/** Seconds either side; empty: the usual ones. */
function Around({ before, after, onChange }: { readonly before: number | null; readonly after: number | null; readonly onChange: (before: number | null, after: number | null) => void }) {
  return (
    <div className="setting"><span>Seconds before, after</span>
      <span className="pair"><NumberField label="Seconds before" unit="" digits={1} max={30} placeholder="usual" value={before} onSet={(v) => onChange(v, after)} /><NumberField label="Seconds after" unit="" digits={1} max={30} placeholder="usual" value={after} onSet={(v) => onChange(before, v)} /></span>
    </div>
  );
}
const seconds = (before: number | null, after: number | null) => ({ ...(before === null ? null : { before_s: before }), ...(after === null ? null : { after_s: after }) });

function Camera({ work, frame, video }: { readonly work: Work; readonly frame: number; readonly video: string | null }) {
  const { status, error, start } = work.follow.jobs.camera;
  const [around, setAround] = useState<readonly [number | null, number | null]>([null, null]);
  const [every, setEvery] = useState<number | null>(null);
  const [useSaved, setUseSaved] = useState(true);
  const record = status?.record ?? null;
  const track = record?.track ?? null;
  const here = track?.frames.find((f) => f.index === frame) ?? null;
  const move = track?.movement ?? null;
  const used = track?.keyframes.filter((k) => k.status === 'used').length ?? 0;
  const p = status?.progress ?? null;
  return (
    <>
      <Section title="The camera" aside={record ? <span className="note">{when(record.created_at)}</span> : null}>
        {status?.state === 'running' ? <Working label={p ? stageText(p.stage) : 'Starting'} usual={p && p.total > 0 ? `${p.done} of ${p.total}` : undefined} value={p ? overallProgress(p) : undefined} max={1} /> : null}
        {track !== null ? (
          <Facts rows={[
            ['Result', `${track.status}${status?.stale ? ', the pitch was saved again since' : ''}`],
            track.shot ? ['Shot', `frames ${track.shot.first_frame} to ${track.shot.last_frame}, ${track.frames.length} followed`] : null,
            ['Stands at', `${at(track.position_m, 2)} m`], ['To within', `${at(track.position_sigma_m, 2)} m`],
            move ? ['Moves', move.label === 'static' ? 'not at all' : `on ${pct(move.moving_share)} of frames`] : null, move ? ['Pan, tilt', `${move.pan_range_deg.toFixed(1)}°, ${move.tilt_range_deg.toFixed(1)}°, up to ${move.max_pan_rate_deg_s.toFixed(1)}°/s`] : null, move ? ['Zoom', `×${move.zoom_ratio.toFixed(2)}, ${move.fov_range_deg[0].toFixed(1)}° to ${move.fov_range_deg[1].toFixed(1)}° across`] : null,
            ['Keyframes', `${used} used of ${track.keyframes.length}`], ['Repeated frames', track.repeated_frames.length], ['Rests on', record!.request.use_saved === false ? 'the frames around alone' : 'the saved pitch too'], ['Took', `${(Object.values(track.timings_ms).reduce((a, b) => a + b, 0) / 1000).toFixed(1)} s`],
          ]} />
        ) : status !== null && status.state !== 'running' ? <p className="note">Not followed yet.</p> : null}
        <Notes of={track?.warnings} />
        <Problem text={error ?? status?.error} />
      </Section>
      {here !== null ? (
        <Section title={`In frame ${frame}`}>
          <Facts rows={[
            ['Found', sourceText(here.source)], ['Focal length', `${here.focal_px.toFixed(0)} px, ${here.fov_deg[0].toFixed(1)}° across${here.uncertainty ? ` ±${pct(here.uncertainty.focal_relative, 1)}` : ''}`], ['Pan, tilt, roll', `${here.pan_deg.toFixed(2)}°, ${here.tilt_deg.toFixed(2)}°, ${here.roll_deg.toFixed(2)}°`],
            ['Moving', `${motionText(here.motion)}, ${here.pan_rate_deg_s.toFixed(1)}°/s, zoom ${pct(here.zoom_rate_s, 1)}/s`], ['Lens', `k ${here.lens_k.toFixed(4)}`], ['Lines off by', px(here.uncertainty?.image_px)], here.motion ? ['Followed by', `${here.motion.inliers} of ${here.motion.features} features`] : null,
          ]} />
        </Section>
      ) : null}
      <Section title="Follow it again">
        <Around before={around[0]} after={around[1]} onChange={(b, a) => setAround([b, a])} />
        <div className="setting"><span>Keyframe every</span><NumberField label="Keyframe every" unit="s" digits={2} min={0.1} max={10} placeholder="usual" value={every} onSet={setEvery} /></div>
        <Check label="Rest on the saved pitch too" on={useSaved} onChange={setUseSaved} />
        <div className="actions"><Button disabled={video === null || work.follow.running !== null} onClick={() => void start({ video_id: video!, use_saved: useSaved, ...seconds(...around), ...(every === null ? null : { keyframe_interval_s: every }) })}>Follow the camera</Button></div>
      </Section>
      {track !== null ? (
        <Section title="Keyframes">
          <Table label="Keyframes" rows={track.keyframes} keyOf={(k) => String(k.index)} columns={[{ head: 'Frame', cell: (k) => k.index }, { head: 'State', cell: (k) => <span style={{ color: KEYFRAME[k.status] }}>{k.status}</span> }, { head: 'From', cell: (k) => k.source }, { head: 'Sure', cell: (k) => k.confidence ?? '–' }, { head: 'Off', right: true, cell: (k) => num(k.disagreement_px, 1) }, { head: 'Why', long: true, cell: (k) => k.note ?? words(k.reason) }]} />
        </Section>
      ) : null}
      <Raw value={record} />
    </>
  );
}

/** Somebody picked in the frame: which track they are really on. */
function Correct({ work, tracks, here }: { readonly work: Work; readonly tracks: readonly PlayerTrack[]; readonly here: ReadonlySet<number> }) {
  const jobs = work.follow.jobs.people;
  const picking = useDev((s) => s.picking === 'track');
  const person = useDev((s) => s.person);
  const [target, setTarget] = useState('');
  const [scope, setScope] = useState<CorrectionScope>('forward');
  const count = jobs.status?.record?.corrections?.length ?? 0;
  const loose = person !== null && person.trackId === null;
  const others = tracks.filter((t) => t.track_id !== person?.trackId).sort((a, b) => Number(here.has(b.track_id)) - Number(here.has(a.track_id)));
  const save = async () => {
    if (person === null || target === '') return;
    const kind = target === 'new' ? 'new' : target === 'none' ? 'remove' : 'assign';
    const done = await jobs.correct({ frame_index: person.frameIndex, detection_id: person.detectionId, action: kind, track_id: kind === 'assign' ? Number(target) : null, scope: loose ? 'frame' : scope });
    if (done) {
      setDev({ person: null });
      setTarget('');
    }
  };
  return (
    <Section title="Put a track right">
      <Check label="Pick people in the frame" on={picking} onChange={(on) => setDev({ picking: on ? 'track' : null, person: null })} />
      {picking && person === null ? <p className="note">Click somebody’s box. Those on no track are grey and dashed.</p> : null}
      {person !== null ? (
        <>
          <p>In frame {person.frameIndex} they are on {person.trackId === null ? 'no track' : `track ${person.trackId}`}.</p>
          <Setting label="They belong on" value={target} onChange={setTarget} options={[['', 'Choose'], ...others.map((t) => [String(t.track_id), `Track ${t.track_id}${here.has(t.track_id) ? ', in this frame' : ''}: ${t.first_frame_index} to ${t.last_frame_index}`] as const), ['new', 'A new track'], ...(loose ? [] : [['none', 'No track'] as const])]} />
          {loose ? null : <Segments label="For" value={scope} options={[['forward', 'From here on'], ['frame', 'This frame only']]} onChange={setScope} />}
          <p className="note">{loose || scope === 'frame' ? 'Only this frame changes.' : 'The rest of both tracks change places, which undoes a swap.'}</p>
          <div className="actions"><Button disabled={target === '' || jobs.correcting} onClick={() => void save()}>Put it right</Button><Button kind="quiet" onClick={() => setDev({ person: null })}>Cancel</Button></div>
        </>
      ) : null}
      {count > 0 ? <div className="actions"><p className="note">{plural(count, 'correction')}, kept when they are followed again.</p><Button disabled={jobs.correcting} onClick={() => void jobs.undoLast()}>Undo the last</Button><Button disabled={jobs.correcting} onClick={() => void jobs.undoAll()}>Undo all</Button></div> : null}
      <Problem text={jobs.correctionError} />
    </Section>
  );
}

function People({ work, frame, video, reads: { saved, again }, onFrame }: { readonly work: Work; readonly frame: number; readonly video: string | null; readonly reads: SavedReads; readonly onFrame: (frame: number) => void }) {
  const { status, error, start } = work.follow.jobs.people;
  const [around, setAround] = useState<readonly [number | null, number | null]>([null, null]);
  const [tracker, setTracker] = useState<string>('botsort');
  const { busy, error: teamError, act } = useAct();
  const record = status?.record ?? null;
  const result = record?.result ?? null;
  const seen = useMemo(() => groupBy(result?.observations ?? [], (o) => o.frame_index), [result]);
  const here = new Set((seen.get(frame) ?? []).map((o) => o.track_id));
  const members = useMemo(() => membersByKey(saved.trackTeams?.result), [saved.trackTeams]);
  const ground = saved.trackGround?.result ?? null;
  const places = useMemo(() => groupBy(ground?.positions ?? [], (q) => q.frame_index), [ground]);
  const standing = new Map((places.get(frame) ?? []).map((q) => [q.track_id, q.position]));
  const p = status?.progress ?? null;
  const setTeam = (track: number, team: string) => void act('team', () => (team === 'auto' ? resetTrackTeam(work.id, track) : setTrackTeam(work.id, track, team === 'none' ? null : (Number(team) as TeamId)))).then(async () => {
    again.trackTeams();
    // Close calls in the incident's frame are settled by these.
    await work.people.reload();
  });
  return (
    <>
      <Column wide={3}>
        <Section title="The people" aside={record ? <span className="note">{when(record.created_at)}</span> : null}>
          {status?.state === 'running' ? <Working label="Finding and following everyone" usual={p ? `${p.done} of ${p.total} frames` : undefined} value={p?.done} max={p?.total} /> : null}
          <Table label="The people" rows={[...(result?.tracks ?? [])].sort((a, b) => Number(here.has(b.track_id)) - Number(here.has(a.track_id)) || a.track_id - b.track_id)} keyOf={(t) => String(t.track_id)} none="Not followed yet." columns={[
            { head: 'Track', cell: (t) => <span className={here.has(t.track_id) ? undefined : 'note'}>{t.track_id}</span> },
            { head: 'Who', cell: (t) => CLASS_LABEL[t.class_name] },
            { head: 'Frames', cell: (t) => <><button type="button" className="link" onClick={() => onFrame(t.first_frame_index)}>{t.first_frame_index}</button> to <button type="button" className="link" onClick={() => onFrame(t.last_frame_index)}>{t.last_frame_index}</button></> },
            { head: 'Unseen', right: true, cell: (t) => t.missing_frames },
            { head: 'Score', right: true, cell: (t) => num(t.mean_confidence) },
            { head: 'Votes', long: true, cell: (t) => Object.entries(t.class_votes).sort((a, b) => b[1] - a[1]).map(([c, n]) => `${words(c)} ${n.toFixed(0)}`).join(', '), tip: 'What the frames took them for, by how sure each was' },
            {
              head: 'Team', cell: (t) => {
                const member = members.get(String(t.track_id));
                if (!member) return '–';
                const auto = teamLetter(member.automatic_team);
                return <Select kind="view" label={`Team of track ${t.track_id}`} disabled={busy !== null} value={member.source === 'corrected' ? (member.team === null ? 'none' : String(member.team)) : 'auto'} onChange={(v) => setTeam(t.track_id, v)} options={[['auto', `Found: ${auto}${member.uncertain ? '?' : ''}${changesTeam(member) ? `, now ${teamLetter(teamAtFrame(member, frame))}` : ''}`], ['0', 'Team A'], ['1', 'Team B'], ['none', 'Neither']]} />;
              },
            },
            { head: 'Stands at', right: true, cell: (t) => { const s = standing.get(t.track_id); return s ? `${at(s.pitch_m, 1)} ±${num(s.uncertainty_m)}` : '–'; } },
            { head: 'From', cell: (t) => { const s = standing.get(t.track_id); return s ? `${METHOD_LABEL[s.method]}${s.airborne ? `, ${m(s.airborne_height_m)} up` : ''}` : ''; } },
          ]} />
          <Problem text={error ?? teamError ?? status?.error} />
          <Notes of={result?.warnings} />
        </Section>
      </Column>
      <Column>
        {result !== null ? <Correct work={work} tracks={result.tracks} here={here} /> : null}
        {result !== null ? (
          <Section title="How they were followed">
            <Facts rows={[['Tracker', `${TRACKER_LABEL[result.tracker.name]}${result.tracker.refine ? ', joined by appearance' : ''}`], ['Frames', `${result.frames[0]?.frame_index} to ${result.frames.at(-1)?.frame_index}`], ['Tracks', result.tracks.length], ['On no track', (result.untracked ?? []).length], ['New numbers after', record?.cuts?.join(', ') || 'no cut'], ['Took', `${result.elapsed_s.toFixed(1)} s`]]} />
            {saved.trackTeams ? <Facts rows={[['Kits apart', pct(saved.trackTeams.result.separation)], ['Close calls', saved.trackTeams.result.members.filter((q) => q.uncertain).length]]} /> : null}
          </Section>
        ) : null}
        {ground !== null ? (
          <Section title="Jumps">
            <Table label="Jumps" rows={ground.airborne} keyOf={(a) => `${a.track_id} ${a.take_off_frame}`} none="Nobody was seen in the air." onPick={(a) => onFrame(a.take_off_frame)} columns={[{ head: 'Track', cell: (a) => a.track_id }, { head: 'Frames', cell: (a) => `${a.take_off_frame} to ${a.landing_frame}` }, { head: 'For', right: true, cell: (a) => `${a.duration_s.toFixed(2)} s` }, { head: 'Up to', right: true, cell: (a) => m(a.peak_height_m) }]} />
            <p className="note">{ground.positions.length.toLocaleString()} positions over {ground.calibrated_frames} of {ground.frames} frames.</p>
            <Notes of={ground.warnings} />
          </Section>
        ) : null}
        <Section title="Follow them again">
          <Setting label="Tracker" value={tracker} options={Object.entries(TRACKER_LABEL)} onChange={setTracker} />
          <Around before={around[0]} after={around[1]} onChange={(b, a) => setAround([b, a])} />
          <div className="actions"><Button disabled={video === null || work.follow.running !== null} onClick={() => void start({ video_id: video!, tracker: tracker as TrackerName, ...seconds(...around) })}>Follow the players</Button></div>
        </Section>
        <Raw value={result === null ? null : { ...record, result: { ...result, observations: `${result.observations.length} of them: download them from Files` } }} />
      </Column>
    </>
  );
}

function Ball({ work, frame, video }: { readonly work: Work; readonly frame: number; readonly video: string | null }) {
  const { status, error, start } = work.follow.jobs.ball;
  const [around, setAround] = useState<readonly [number | null, number | null]>([null, null]);
  const record = status?.record ?? null;
  const result = record?.result ?? null;
  const here = result?.points.find((q) => q.frame_index === frame) ?? null;
  const found = result?.frames.find((f) => f.frame_index === frame)?.detections ?? [];
  const p = status?.progress ?? null;
  return (
    <>
      <Section title="The ball" aside={record ? <span className="note">{when(record.created_at)}</span> : null}>
        {status?.state === 'running' ? <Working label="Finding and following the ball" usual={p ? `${p.done} of ${p.total} frames` : undefined} value={p?.done} max={p?.total} /> : null}
        {result !== null ? (
          <Facts rows={[
            ['Frames', `${result.first_frame_index} to ${result.last_frame_index}`], ...(['detected', 'flow', 'interpolated', 'predicted'] as const).map((s) => [sentence(SOURCE_LABEL[s]), result.points.filter((q) => q.source === s).length] as const), ['Pieces', result.segments.length],
            ['Detector', result.detector.name], ['Counts from', num(result.detector.threshold)], ['Players left out', record!.people_masked ? 'yes' : 'no'], ['Took', `${num(result.elapsed_s, 1)} s`],
          ]} />
        ) : status !== null && status.state !== 'running' ? <p className="note">Not followed yet.</p> : null}
        <Notes of={result?.warnings} />
        <Problem text={error ?? status?.error} />
      </Section>
      {result !== null ? (
        <Section title={`In frame ${frame}`}>
          {here !== null ? <Facts rows={[['It was', SOURCE_LABEL[here.source]], ['At', `${here.x.toFixed(1)}, ${here.y.toFixed(1)} ±${px(here.uncertainty_px)}`], ['Speed', `${Math.hypot(...here.velocity).toFixed(1)} px a frame`], ['Size', px(here.size)], ['Trust', pct(here.reliability)], ['Since it was found', plural(here.frames_since_detection, 'frame')]]} /> : <p className="note">It is not followed there.</p>}
          <Table label="Candidates" rows={found} keyOf={(d) => `${d.x} ${d.y}`} none="The detector found nothing there." columns={[{ head: 'Candidate', cell: (d) => `${d.x.toFixed(0)}, ${d.y.toFixed(0)}` }, { head: 'Score', right: true, cell: (d) => d.confidence.toFixed(3) }, { head: 'Size', right: true, cell: (d) => px(d.width) }]} />
        </Section>
      ) : null}
      <Section title="Follow it again">
        <Around before={around[0]} after={around[1]} onChange={(b, a) => setAround([b, a])} />
        <div className="actions"><Button disabled={video === null || work.follow.running !== null} onClick={() => void start({ video_id: video!, ...seconds(...around) })}>Follow the ball</Button></div>
      </Section>
      <Raw value={record} />
    </>
  );
}

export function TracksTab({ work, moment, reads }: { readonly work: Work; readonly moment: Moment; readonly reads: SavedReads }) {
  const onMoment = work.step.id === 'moment';
  const video = work.video.status === 'ready' ? (work.video.video?.id ?? null) : null;
  const goTo = (frame: number) => {
    if (!onMoment) work.goTo(stepIndex('moment'));
    moment.goTo(frame);
  };
  const track = work.follow.jobs.camera.status?.record?.track ?? null;
  return (
    <div className="dev-page">
      <header>
        <span>{onMoment ? `Frame ${moment.frame}, on the footage above` : `Frame ${moment.frame}. Go to Moment to see it, and to go through the others.`}</span>
        {onMoment ? null : <Button onClick={() => work.goTo(stepIndex('moment'))}>Go to Moment</Button>}
        {video === null ? <em>The video is not open, so nothing can be followed again.</em> : null}
      </header>
      <Columns>
        <Column>
          {track !== null && track.frames.length > 0 ? <Section><Strip track={track} frame={moment.frame} onFrame={goTo} /></Section> : null}
          <Camera work={work} frame={moment.frame} video={video} />
        </Column>
        <People work={work} frame={moment.frame} video={video} reads={reads} onFrame={goTo} />
        <Column><Ball work={work} frame={moment.frame} video={video} /></Column>
      </Columns>
    </div>
  );
}
