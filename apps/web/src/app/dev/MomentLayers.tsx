/** What the developer tools draw over any frame of the video, on the Moment step: what was followed through the frames round the incident. */
import { useMemo } from 'react';
import { refinedFrame } from '../../passes/pass-scan-api';
import { scenePitch } from '../../scene/incident-scene';
import { distortPixel } from '../../scene/virtual-camera';
import { membersByKey, teamAtFrame } from '../../teams/teams-api';
import { SOURCE_COLOUR, trailOf, type BallTrack, type BallTrackPoint } from '../../video/ball-track-api';
import type { CameraTrack, TrackedFrame } from '../../video/camera-track-api';
import { trackColour, type PlayerTracking } from '../../video/player-tracks-api';
import { framePath, markingsOf } from '../pitch';
import type { Moment } from '../moment/use-moment';
import { kitColour, QUIET } from './colours';
import { Box, Foothold, Label, path, type Px } from './draw';
import type { SlotProps } from './slots';
import { setDev, useDev } from './store';

/** From the pitch to a frame's pixels, through that frame's own camera; it stands still while it turns. */
export function throughFrame(f: TrackedFrame, [cx, cy, cz]: readonly [number, number, number], width: number, height: number) {
  const lens = { focal: f.focal_px, cx: width / 2, cy: height / 2, width, height, lensK: f.lens_k };
  return (x: number, z: number): Px | null => {
    const d = [x - cx, -cy, z - cz];
    const [right, down, ahead] = f.rotation_world_to_camera.map((r) => r[0] * d[0] + r[1] * d[1] + r[2] * d[2]);
    return ahead < 0.5 ? null : distortPixel([(f.focal_px * right) / ahead + width / 2, (f.focal_px * down) / ahead + height / 2], lens);
  };
}

function Pitch({ track, moment: m, u }: { readonly track: CameraTrack; readonly moment: Moment; readonly u: number }) {
  const byIndex = useMemo(() => new Map(track.frames.map((f) => [f.index, f])), [track]);
  const markings = useMemo(() => (track.dimensions === null ? [] : markingsOf(scenePitch(track.dimensions))), [track.dimensions]);
  const f = byIndex.get(m.frame);
  if (!f || track.position_m === null) return null;
  const map = { toFrame: throughFrame(f, track.position_m, track.image_width, track.image_height), width: track.image_width, height: track.image_height };
  return (
    <g fill="none">
      {markings.map((line) => {
        const d = framePath(map, line.points);
        return d ? <g key={line.id}><path d={d} stroke="#000" strokeOpacity={0.4} strokeWidth={3.5 * u} /><path d={d} stroke="#58a6ff" strokeWidth={1.5 * u} /></g> : null;
      })}
    </g>
  );
}

/** By frame, so that going through the video does not look through all of it each time. */
export function groupBy<T>(all: readonly T[], frameOf: (item: T) => number): ReadonlyMap<number, readonly T[]> {
  const out = new Map<number, T[]>();
  for (const item of all) {
    const list = out.get(frameOf(item));
    if (list) list.push(item);
    else out.set(frameOf(item), [item]);
  }
  return out;
}

function Tracks({ tracking, frame, u }: { readonly tracking: PlayerTracking; readonly frame: number; readonly u: number }) {
  const byTeam = useDev((s) => s.layers.trackTeams === true);
  const teams = useDev((s) => s.saved.trackTeams);
  const picking = useDev((s) => s.picking === 'track');
  const picked = useDev((s) => s.person);
  const seen = useMemo(() => groupBy(tracking.observations, (o) => o.frame_index), [tracking]);
  const loose = useMemo(() => groupBy(tracking.untracked ?? [], (o) => o.frame_index), [tracking]);
  const members = useMemo(() => membersByKey(teams?.result), [teams]);
  const people = [
    ...(seen.get(frame) ?? []).map((o) => ({ detection: o.detection, track: o.track_id as number | null })),
    ...(picking ? (loose.get(frame) ?? []).map((o) => ({ detection: o.detection, track: null })) : []),
  ];
  return (
    <>
      {people.map(({ detection: d, track }) => {
        const member = track === null ? undefined : members.get(String(track));
        const colour = track === null ? QUIET : byTeam && member ? kitColour(teamAtFrame(member, frame)) : trackColour(track);
        const on = picked?.frameIndex === frame && picked.detectionId === d.id;
        const { box } = d;
        return (
          <g key={d.id}>
            <Box box={box} u={u} colour={on ? '#fff' : colour} thick={on} dashed={track === null || (byTeam && member?.uncertain)} label={track === null ? 'no track' : String(track)} />
            {picking ? (
              <rect x={box.x_min} y={box.y_min} width={box.x_max - box.x_min} height={box.y_max - box.y_min} fill="transparent" style={{ cursor: 'pointer' }}
                onPointerDown={(e) => { e.stopPropagation(); setDev({ person: { frameIndex: frame, detectionId: d.id, trackId: track, box } }); }} />
            ) : null}
          </g>
        );
      })}
    </>
  );
}

function Ball({ track, frame, u }: { readonly track: BallTrack; readonly frame: number; readonly u: number }) {
  const layers = useDev((s) => s.layers);
  const points = useMemo(() => new Map(track.points.map((p): [number, BallTrackPoint] => [p.frame_index, p])), [track]);
  const found = useMemo(() => new Map(track.frames.map((f) => [f.frame_index, f.detections])), [track]);
  const here = points.get(frame);
  const trail = layers.ballTrack ? trailOf(points, frame) : [];
  return (
    <g fill="none">
      {layers.candidates ? (found.get(frame) ?? []).map((d, i) => (
        <g key={i}><circle cx={d.x} cy={d.y} r={Math.max(d.width, 6 * u) / 2} stroke={QUIET} strokeWidth={1.25 * u} /><Label x={d.x + 8 * u} y={d.y - 6 * u} u={u} colour={QUIET}>{d.confidence.toFixed(2)}</Label></g>
      )) : null}
      {trail.slice(1).map((p, i) => <line key={p.frame_index} x1={trail[i].x} y1={trail[i].y} x2={p.x} y2={p.y} stroke={SOURCE_COLOUR[p.source]} strokeWidth={1.5 * u} strokeDasharray={p.source === 'detected' ? undefined : `${3 * u} ${3 * u}`} />)}
      {layers.ballTrack && here ? (
        <>
          <circle cx={here.x} cy={here.y} r={11 * u} stroke={SOURCE_COLOUR[here.source]} strokeWidth={2 * u} strokeDasharray={here.source === 'detected' ? undefined : `${4 * u} ${3 * u}`} />
          {here.source === 'detected' ? null : <circle cx={here.x} cy={here.y} r={2 * here.uncertainty_px} stroke={SOURCE_COLOUR[here.source]} strokeWidth={u} strokeDasharray={`${u} ${3 * u}`} />}
        </>
      ) : null}
    </g>
  );
}

/** Why the frame could be the contact: the ball in every frame of the window, and the part nearest it. */
function Contact({ moment: m, u }: { readonly moment: Moment; readonly u: number }) {
  const touch = m.chosen?.touch;
  if (!touch) return null;
  const f = refinedFrame(touch, m.frame);
  const balls = (touch.refinement?.frames ?? []).flatMap((r) => (r.ball === null ? [] : [{ ...r, ball: r.ball }]));
  return (
    <g fill="none" stroke="#ff5c8a">
      <path d={path(balls.map((r) => r.ball))} strokeOpacity={0.6} strokeWidth={u} />
      {balls.map((r) => <circle key={r.frame_index} cx={r.ball[0]} cy={r.ball[1]} r={(r.frame_index === m.frame ? 5 : 3) * u} fill={r.ball_source === 'detected' ? '#ff5c8a' : 'none'} strokeWidth={1.25 * u} strokeDasharray={r.ball_source === 'weak' ? `${2 * u} ${2 * u}` : undefined} />)}
      {f?.ball && f.part_point ? (
        <g stroke="#7cf0ff">
          <line x1={f.part_point[0]} y1={f.part_point[1]} x2={f.ball[0]} y2={f.ball[1]} strokeWidth={1.75 * u} />
          <circle cx={f.part_point[0]} cy={f.part_point[1]} r={3.5 * u} fill="#7cf0ff" />
          {f.distance !== null ? <Label x={f.part_point[0] + 8 * u} y={f.part_point[1] + 14 * u} u={u} colour="#7cf0ff">{f.distance.toFixed(2)} body heights</Label> : null}
        </g>
      ) : null}
    </g>
  );
}

export function MomentLayers({ moment: m, u }: SlotProps['moment']) {
  const layers = useDev((s) => s.layers);
  const saved = useDev((s) => s.saved);
  const picking = useDev((s) => s.picking);
  const feet = useMemo(() => groupBy(saved.trackGround?.result.positions ?? [], (p) => p.frame_index), [saved.trackGround]);
  return (
    <>
      {layers.framePitch && saved.camera?.track.status === 'ok' ? <Pitch track={saved.camera.track} moment={m} u={u} /> : null}
      {(layers.tracks || layers.trackTeams || picking === 'track') && saved.tracks ? <Tracks tracking={saved.tracks.result} frame={m.frame} u={u} /> : null}
      {layers.trackFeet ? (feet.get(m.frame) ?? []).map((p) => <Foothold key={p.track_id} position={p.position} u={u} />) : null}
      {(layers.ballTrack || layers.candidates) && saved.ball ? <Ball track={saved.ball.result} frame={m.frame} u={u} /> : null}
      {layers.contact ? <Contact moment={m} u={u} /> : null}
    </>
  );
}
