/** The video frame with the current step drawn on it. Colours come from the mockup. */
import { useMemo } from 'react';
import { framePixel } from '../../src/scene/virtual-camera';
import { attackers, ball, CHOSEN_FRAME, frameUrl, lineX, paneAt, people, pitch, scene, WHOLE_PLANE, type StepId } from './data';

export interface FootageColours {
  readonly plane: string;
  readonly blue: string;
  readonly gold: string;
  readonly keeper: string;
  readonly pitch: string;
}

const camera = scene.world.camera!;
const W = 1280;
const H = 720;
type P3 = [number, number, number];
const path = (points: readonly P3[]) =>
  points
    .map((p) => framePixel(camera, p))
    .filter((p) => p !== null && Math.abs(p[0]) < 3 * W && Math.abs(p[1]) < 3 * H)
    .map((p) => p!.map((v) => v.toFixed(1)).join(','))
    .join(' ');
const straight = (x0: number, z0: number, x1: number, z1: number): P3[] =>
  Array.from({ length: 41 }, (_, i) => [x0 + ((x1 - x0) * i) / 40, 0, z0 + ((z1 - z0) * i) / 40]);

function pitchLines(): string[] {
  const c = pitch.width / 2;
  const box = (depth: number, width: number) => [
    straight(0, c - width / 2, depth, c - width / 2),
    straight(depth, c - width / 2, depth, c + width / 2),
    straight(depth, c + width / 2, 0, c + width / 2),
  ];
  const half = Math.acos((pitch.penaltyAreaDepth - pitch.penaltySpotDistance) / pitch.centreCircleRadius);
  const arc: P3[] = Array.from({ length: 31 }, (_, i) => {
    const t = -half + (2 * half * i) / 30;
    return [pitch.penaltySpotDistance + pitch.centreCircleRadius * Math.cos(t), 0, c + pitch.centreCircleRadius * Math.sin(t)];
  });
  return [
    straight(0, 0, 0, pitch.width),
    straight(0, 0, 40, 0),
    ...box(pitch.penaltyAreaDepth, pitch.penaltyAreaWidth),
    ...box(pitch.goalAreaDepth, pitch.goalAreaWidth),
    arc,
  ].map(path);
}

const BONES: readonly (readonly [string, string])[] = [
  ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'], ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'], ['left_hip', 'right_hip'], ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
];

export function Footage({
  step,
  frame,
  selected,
  onSelect,
  colours,
  crop = [0, 0, W, H],
  fit = 'meet',
  names = true,
  person,
  onPerson,
  wholePlane = false,
  nameOf = (key) => people.find((p) => p.key === key)!.name,
  className,
}: {
  readonly step: StepId;
  readonly frame: number;
  readonly selected: string;
  readonly onSelect?: (key: string) => void;
  readonly colours: FootageColours;
  /** Part of the frame to show: x, y, width, height in its pixels. */
  readonly crop?: readonly [number, number, number, number];
  /** Fill the element (slice) or show all of the frame (meet). */
  readonly fit?: 'meet' | 'slice';
  readonly names?: boolean;
  /** Anyone, not only the attackers: who is picked in the earlier steps. */
  readonly person?: string;
  readonly onPerson?: (key: string) => void;
  readonly wholePlane?: boolean;
  readonly nameOf?: (key: string) => string;
  readonly className?: string;
}) {
  const lines = useMemo(() => pitchLines(), []);
  const plane = useMemo(() => {
    const pane = wholePlane ? WHOLE_PLANE : paneAt(selected);
    return {
      ground: path(straight(lineX, 0, lineX, pitch.width)),
      pane: path([...straight(lineX, pane.from, lineX, pane.to), ...straight(lineX, pane.to, lineX, pane.from).map(([x, , z]): P3 => [x, pane.height, z])]),
    };
  }, [selected, wholePlane]);
  const px = crop[2] / 900;
  // The overlays belong to the chosen frame only.
  const on = frame === CHOSEN_FRAME;
  return (
    <svg
      className={className}
      viewBox={crop.join(' ')}
      preserveAspectRatio={`xMidYMid ${fit}`}
      role="img"
      aria-label={`Frame ${frame} of the video`}
      style={{ display: 'block', width: '100%', height: '100%' }}
    >
      {/* A picture inside the picture: nothing is drawn outside the frame. */}
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
      <image href={frameUrl(frame)} width={W} height={H} />
      {on && step === 'pitch'
        ? lines.map((d) => <polyline key={d} points={d} fill="none" stroke={colours.pitch} strokeWidth={2.5 * px} />)
        : null}
      {on && step === 'offside' ? (
        <>
          <polygon points={plane.pane} fill={colours.plane} fillOpacity={0.3} stroke={colours.plane} strokeWidth={1.5 * px} />
          <polyline points={plane.ground} fill="none" stroke={colours.plane} strokeWidth={3.5 * px} />
        </>
      ) : null}
      {on && step === 'bodies'
        ? scene.reprojection!.people.map((p) => {
            const at = new Map(p.points.map((q) => [q.name, q.predicted_px]));
            const kit = people.find((q) => q.key === p.key)!.kit;
            return (
              <g key={p.key} stroke={colours[kit]} strokeWidth={2.6 * px} strokeLinecap="round">
                {BONES.map(([a, b]) => {
                  const [p0, p1] = [at.get(a), at.get(b)];
                  return p0 && p1 ? <line key={a + b} x1={p0[0]} y1={p0[1]} x2={p1[0]} y2={p1[1]} /> : null;
                })}
              </g>
            );
          })
        : null}
      {on
        ? people.map((p) => {
            const attacker = attackers.find((a) => a.key === p.key);
            const boxed = step === 'players' || step === 'teams';
            const chosen = step === 'offside' && p.key === selected;
            const label = step === 'offside' ? (attacker || p.role === 'Second-last opponent' ? nameOf(p.key) : null) : step === 'teams' ? nameOf(p.key) : null;
            const pick = step !== 'offside' && onPerson ? onPerson : attacker ? onSelect : undefined;
            const picked = step !== 'offside' && step !== 'moment' && step !== 'pitch' && p.key === person;
            const { x, y, w, h } = p.box;
            // The defender stands right by the attacker: their names would meet above them.
            const beside = p.role === 'Second-last opponent';
            return (
              <g key={p.key} onClick={pick ? () => pick(p.key) : undefined} style={pick ? { cursor: 'pointer' } : undefined}>
                <rect
                  x={x - 4}
                  y={y - 4}
                  width={w + 8}
                  height={h + 8}
                  fill={step === 'teams' ? colours[p.kit] : 'transparent'}
                  fillOpacity={0.25}
                  stroke={picked ? '#fff' : boxed ? (step === 'teams' ? colours[p.kit] : colours.pitch) : chosen ? colours.plane : 'none'}
                  strokeWidth={(picked ? 3.5 : 2) * px}
                />
                {names && label ? (
                  <text
                    x={beside ? x + w + 9 * px : x + w / 2}
                    y={beside ? y + 8 * px : y - 11 * px}
                    textAnchor={beside ? 'start' : 'middle'}
                    fontSize={13 * px}
                    fontWeight={600}
                    fill="#fff"
                    stroke="#000"
                    strokeOpacity={0.75}
                    strokeWidth={3.5 * px}
                    paintOrder="stroke"
                  >
                    {label}
                  </text>
                ) : null}
              </g>
            );
          })
        : null}
      {on && step === 'players' ? (
        <circle cx={ball.image[0]} cy={ball.image[1]} r={13} fill="none" stroke={colours.pitch} strokeWidth={2.5 * px} />
      ) : null}
      </svg>
    </svg>
  );
}
