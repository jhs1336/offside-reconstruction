import { useEffect, useMemo, useRef, useState, type ComponentRef } from 'react';
import { Canvas, useThree, type ThreeEvent } from '@react-three/fiber';
import { Html, Line, OrbitControls, PerspectiveCamera } from '@react-three/drei';
import { Pitch } from './Pitch';
import { Goal } from './Goal';
import { WorldGoals } from './WorldGoals';
import { RecordingCamera } from './RecordingCamera';
import { VirtualCamera } from './VirtualCamera';
import { Player, DEFAULT_PLAYER_HEIGHT } from './Player';
import { Ball } from './Ball';
import { BodyMesh } from '../bodies/BodyMesh';
import { LEVEL_COLOUR, LEVEL_LABEL, LEVEL_MARK, LEVELS, type Thresholds } from '../bodies/confidence';
import { cameraPresetFor } from './camera-presets';
import type { PitchDimensions } from './pitch-dimensions';
import {
  sceneBall,
  sceneFigures,
  scenePitch,
  sourceCameraView,
  VIEW_LABEL,
  type CameraView,
  type IncidentView,
  type SceneBody,
  type SceneFigure,
} from './incident-scene';
import type { OffsideSelection } from '../selection/selection-api';
import type { SceneReprojection, WorldScene } from '../world/world-api';
import { ReprojectionLegend, ReprojectionOverlay } from '../world/ReprojectionOverlay';
import { BALL_COLOUR, BALL_KEY, ROLE_TAG } from '../selection/selection';

interface IncidentSceneProps {
  readonly selection: OffsideSelection;
  readonly selectedKey: string | null;
  /** A person's key, or `ball`. */
  readonly onPick: (key: string) => void;
  /** Width over height of the video frame: the scene is drawn the same shape. */
  readonly aspect: number;
  readonly active?: boolean;
  /** Reconstructed bodies by person key, drawn instead of the simple figures. */
  readonly bodies?: ReadonlyMap<string, SceneBody> | null;
  /** Colour the bodies' parts by confidence (grey high, amber medium, red low), with a legend. */
  readonly highlightUncertain?: boolean;
  readonly thresholds?: Thresholds;
  /** The backend's world scene: where every object is drawn, once loaded. */
  readonly world?: WorldScene | null;
  /** The video frame, to compare with the scene seen through the recording camera. */
  readonly frameSrc?: string | null;
  /** The scene drawn back into the frame: shown over the recording camera's view on demand. */
  readonly reprojection?: SceneReprojection | null;
}

type OrbitControlsImpl = ComponentRef<typeof OrbitControls>;
/** A press that moved this far (px) was an orbit, not a click. */
const CLICK_SLOP_PX = 4;
const DEFAULT_FOV = 45;
const DOUBLE_SIDE = 2;

function IncidentCameraRig({
  pitch,
  view,
  nonce,
  source,
  lineX,
  locked,
}: {
  readonly pitch: PitchDimensions;
  readonly view: IncidentView;
  readonly nonce: number;
  readonly source: CameraView | null;
  readonly lineX: number;
  /** Looking through the recording camera: no orbiting. */
  readonly locked: boolean;
}) {
  const { camera } = useThree();
  const controls = useRef<OrbitControlsImpl | null>(null);
  const cx = pitch.length / 2;
  const cz = pitch.width / 2;

  useEffect(() => {
    let position: readonly [number, number, number];
    let target: readonly [number, number, number];
    if (view === 'camera' && source !== null) {
      ({ position, target } = source);
    } else {
      const preset = cameraPresetFor(
        view === 'line' ? 'offside' : view === 'camera' ? 'default' : view,
        pitch,
        lineX,
      );
      ({ position, target } = preset);
    }
    camera.position.set(position[0], position[1], position[2]);
    if (controls.current) {
      controls.current.target.set(target[0], target[1], target[2]);
      controls.current.update();
    } else {
      camera.lookAt(target[0], target[1], target[2]);
    }
    // nonce: the same view re-applies on a repeat click.
  }, [view, nonce, source, lineX, pitch, camera]);

  return (
    <OrbitControls
      ref={controls}
      makeDefault
      enabled={!locked}
      enableDamping
      target={[cx, 0, cz]}
      minPolarAngle={0}
      maxPolarAngle={Math.PI / 2 - 0.02}
      minDistance={2}
      maxDistance={400}
    />
  );
}

function GroundRing({
  x,
  z,
  inner,
  outer,
  colour,
}: {
  readonly x: number;
  readonly z: number;
  readonly inner: number;
  readonly outer: number;
  readonly colour: string;
}) {
  return (
    <mesh position={[x, 0.03, z]} rotation={[-Math.PI / 2, 0, 0]}>
      <ringGeometry args={[inner, outer, 40]} />
      <meshBasicMaterial color={colour} side={DOUBLE_SIDE} />
    </mesh>
  );
}

function Figure({
  figure,
  hovered,
  onPick,
  onHover,
  highlight,
  thresholds,
}: {
  readonly figure: SceneFigure;
  readonly hovered: boolean;
  readonly onPick: (key: string) => void;
  readonly onHover: (key: string | null) => void;
  readonly highlight: boolean;
  readonly thresholds?: Thresholds;
}) {
  // The rings go on the pitch under the person as drawn: their reconstructed
  // body's feet (wherever its reconstruction put it), else their ground position.
  const [x, y, z] = figure.position;
  const click = (event: ThreeEvent<MouseEvent>) => {
    event.stopPropagation();
    if (event.delta <= CLICK_SLOP_PX) onPick(figure.key);
  };
  const name = figure.role !== null ? `${ROLE_TAG[figure.role]} ${figure.key}` : figure.key;
  const tag = highlight && figure.quality !== null ? `${name} · quality ${Math.round(figure.quality * 100)}%` : name;
  return (
    <group
      onClick={click}
      onPointerOver={(e) => {
        e.stopPropagation();
        onHover(figure.key);
      }}
      onPointerOut={() => onHover(null)}
    >
      {figure.body !== null ? (
        <group position={[...figure.bodyOffset]}>
          <BodyMesh geometry={figure.body} colour={figure.colour} highlight={highlight} thresholds={thresholds} />
        </group>
      ) : (
        <Player position={[...figure.position]} rotation={[...figure.rotation]} teamColor={figure.colour} />
      )}
      {/* An invisible, easier target than the thin limbs. */}
      <mesh position={[x, y + DEFAULT_PLAYER_HEIGHT / 2, z]}>
        <cylinderGeometry args={[0.5, 0.5, DEFAULT_PLAYER_HEIGHT, 12]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
      {figure.roleColour !== null ? (
        <GroundRing x={x} z={z} inner={0.55} outer={0.8} colour={figure.roleColour} />
      ) : null}
      {figure.selected || hovered ? (
        <GroundRing x={x} z={z} inner={0.95} outer={1.1} colour={figure.selected ? '#ffffff' : '#cbd5e1'} />
      ) : null}
      {figure.airborne && y > 0.05 ? (
        <Line
          points={[
            [x, 0.02, z],
            [x, y, z],
          ]}
          color={figure.colour}
          lineWidth={1}
          dashed
          dashSize={0.15}
          gapSize={0.1}
        />
      ) : null}
      {/* Always mounted and hidden instead: drei's Html makes its own React
          root, and unmounting one on every hover warns in React 19. */}
      <Html position={[x, y + DEFAULT_PLAYER_HEIGHT + 0.5, z]} center zIndexRange={[10, 0]} pointerEvents="none">
        <div
          className={figure.selected ? 'scene-label scene-label--selected' : 'scene-label'}
          style={{
            borderColor: figure.roleColour ?? figure.colour,
            display: figure.role !== null || figure.selected || hovered ? undefined : 'none',
          }}
        >
          <span className="scene-label__id">{figure.airborne ? `${tag} · in the air` : tag}</span>
        </div>
      </Html>
    </group>
  );
}

/** What the body colours mean while the uncertain parts are highlighted. */
function ConfidenceLegend() {
  return (
    <ul className="incident-scene__legend" aria-label="Body part confidence">
      {LEVELS.map((level) => (
        <li key={level}>
          <span className="incident-scene__swatch" style={{ background: LEVEL_COLOUR[level] }} aria-hidden="true" />
          {LEVEL_MARK[level]} {LEVEL_LABEL[level]}
        </li>
      ))}
    </ul>
  );
}

/**
 * The incident in 3D: the calibration's pitch, every person of the
 * selection at their pitch position in their team's colour (their
 * reconstructed body when there is one, else a simple figure), a ring in
 * their role's colour under each selected one, and the ball. Clicking a
 * person or the ball picks the same object as clicking it on the frame.
 */
export function IncidentScene({
  selection,
  selectedKey,
  onPick,
  aspect,
  active = true,
  bodies = null,
  highlightUncertain = false,
  thresholds,
  world = null,
  frameSrc = null,
  reprojection = null,
}: IncidentSceneProps) {
  const pitch = useMemo(() => scenePitch(selection.dimensions), [selection.dimensions]);
  const figures = useMemo(
    () => sceneFigures(selection, selectedKey, bodies, world),
    [selection, selectedKey, bodies, world],
  );
  const ball = useMemo(() => sceneBall(selection, selectedKey, world), [selection, selectedKey, world]);
  const worldCamera = world?.camera ?? null;
  const computed = selection.camera ? sourceCameraView(selection.camera, worldCamera) : null;
  // Kept by value: a refetched selection or world scene with the same camera does not move the view.
  const sourceKey = computed === null ? '' : JSON.stringify(computed);
  const source = useMemo(() => (sourceKey === '' ? null : (JSON.parse(sourceKey) as CameraView)), [sourceKey]);
  const [view, setView] = useState<{ view: IncidentView; nonce: number }>(() => ({
    view: source !== null ? 'camera' : 'default',
    nonce: 0,
  }));
  const [hovered, setHovered] = useState<string | null>(null);
  const [showCamera, setShowCamera] = useState(true);
  const [lens, setLens] = useState(true);
  const [videoOpacity, setVideoOpacity] = useState(0);
  const [difference, setDifference] = useState(false);
  const [orbit, setOrbit] = useState(false);
  const [showReprojection, setShowReprojection] = useState(false);
  // Through the recording camera exactly (rotation, principal point, lens) once the world scene has it.
  const looking = view.view === 'camera' && worldCamera !== null;
  // The video lines up with the render only at the camera's own pose: not while orbiting.
  const comparing = looking && !orbit && frameSrc !== null;
  const videoShown = comparing && (difference || videoOpacity > 0);
  // In frame pixels (lens included): lines up only at the camera's own pose.
  const reprojecting = looking && !orbit && showReprojection && reprojection !== null && worldCamera !== null;
  const goals = world?.goals ?? [];
  const lineX = selection.line?.x_m ?? pitch.length / 2;
  // The video camera's field of view; the others use the default.
  const fov = view.view === 'camera' && source !== null ? source.fov : DEFAULT_FOV;
  const views: IncidentView[] = source !== null ? ['camera', 'default', 'top', 'sideline', 'line'] : ['default', 'top', 'sideline', 'line'];

  return (
    <div
      // Reprojecting: the floating name labels would cover the joints.
      className={reprojecting ? 'incident-scene incident-scene--reprojecting' : 'incident-scene'}
      // The frame's shape exactly, also when the height limit binds: the virtual camera needs it.
      style={{
        aspectRatio: String(aspect),
        width: `min(100%, calc(68vh * ${aspect}))`,
        cursor: hovered ? 'pointer' : undefined,
      }}
    >
      <Canvas shadows dpr={[1, 2]} frameloop={active ? 'always' : 'never'}>
        <PerspectiveCamera makeDefault fov={fov} near={0.1} far={1000} position={[pitch.length / 2, 55, pitch.width + 60]} />
        <color attach="background" args={['#0b1020']} />
        <ambientLight intensity={0.6} />
        <directionalLight position={[pitch.length / 2 + 40, 80, pitch.width / 2 - 80]} intensity={1.1} castShadow />
        <Pitch dimensions={pitch} />
        {goals.length > 0 ? (
          <WorldGoals goals={goals} />
        ) : (
          <>
            <Goal dimensions={pitch} end="near" />
            <Goal dimensions={pitch} end="far" />
          </>
        )}
        {worldCamera !== null && showCamera && view.view !== 'camera' ? <RecordingCamera camera={worldCamera} /> : null}
        {figures.map((f) => (
          <Figure
            key={f.key}
            figure={f}
            hovered={hovered === f.key}
            onPick={onPick}
            onHover={setHovered}
            highlight={highlightUncertain}
            thresholds={thresholds}
          />
        ))}
        {ball !== null ? (
          <group
            onClick={(e) => {
              e.stopPropagation();
              if (e.delta <= CLICK_SLOP_PX) onPick(BALL_KEY);
            }}
            onPointerOver={(e) => {
              e.stopPropagation();
              setHovered(BALL_KEY);
            }}
            onPointerOut={() => setHovered(null)}
          >
            <Ball position={[ball.position[0], ball.position[1], ball.position[2]]} color={BALL_COLOUR} />
            <mesh position={[ball.position[0], ball.position[1], ball.position[2]]}>
              <sphereGeometry args={[0.6, 12, 8]} />
              <meshBasicMaterial transparent opacity={0} depthWrite={false} />
            </mesh>
            {ball.path !== null ? (
              <Line
                points={ball.path.map((q) => [q[0], q[1], q[2]] as [number, number, number])}
                color={BALL_COLOUR}
                lineWidth={1.5}
                transparent
                opacity={0.6}
              />
            ) : null}
            {ball.raised ? (
              <Line
                points={[
                  [ball.position[0], 0.02, ball.position[2]],
                  [ball.position[0], ball.position[1], ball.position[2]],
                ]}
                color={BALL_COLOUR}
                lineWidth={1}
                dashed
                dashSize={0.2}
                gapSize={0.15}
              />
            ) : null}
            {ball.selected || hovered === BALL_KEY ? (
              <GroundRing x={ball.position[0]} z={ball.position[2]} inner={0.3} outer={0.4} colour="#ffffff" />
            ) : null}
            <Html position={[ball.position[0], ball.position[1] + 0.6, ball.position[2]]} center zIndexRange={[10, 0]} pointerEvents="none">
              <div className={ball.selected ? 'scene-label scene-label--selected' : 'scene-label'}>
                <span className="scene-label__id">{ball.airborne ? `Ball · ${ball.position[1].toFixed(1)} m up` : 'Ball'}</span>
              </div>
            </Html>
          </group>
        ) : null}
        <IncidentCameraRig
          pitch={pitch}
          view={view.view}
          nonce={view.nonce}
          source={source}
          lineX={lineX}
          locked={looking && !orbit}
        />
        {looking ? <VirtualCamera camera={worldCamera} lens={lens} follow={!orbit} /> : null}
      </Canvas>
      {videoShown ? (
        <img
          className="incident-scene__video"
          src={frameSrc}
          alt=""
          // Difference: the whole frame against the render (black where they agree).
          style={difference ? { opacity: 1, mixBlendMode: 'difference' } : { opacity: videoOpacity }}
        />
      ) : null}
      {reprojecting ? (
        <>
          <ReprojectionOverlay
            reprojection={reprojection}
            width={worldCamera.image_width}
            height={worldCamera.image_height}
            selectedKey={selectedKey}
            className="incident-scene__reprojection"
          />
          <ReprojectionLegend />
        </>
      ) : null}
      {highlightUncertain && bodies !== null && bodies.size > 0 ? <ConfidenceLegend /> : null}
      <div className="incident-scene__bar">
        <div className="incident-scene__views" role="group" aria-label="3D views">
          {views.map((v) => (
            <button
              key={v}
              type="button"
              aria-pressed={view.view === v}
              onClick={() => setView((prev) => ({ view: v, nonce: prev.nonce + 1 }))}
            >
              {VIEW_LABEL[v]}
            </button>
          ))}
        </div>
        <div className="incident-scene__compare" role="group" aria-label="Recording camera">
          {looking ? (
            <>
              {frameSrc !== null ? (
                <>
                  <label title={orbit ? 'Turn Orbit off to compare: the video lines up only at the camera' : undefined}>
                    Video
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={videoOpacity}
                      disabled={!comparing || difference}
                      aria-label="Video over the render"
                      onChange={(e) => setVideoOpacity(Number(e.target.value))}
                    />
                  </label>
                  <label title="The video against the render: black where they agree">
                    <input
                      type="checkbox"
                      checked={difference}
                      disabled={!comparing}
                      onChange={(e) => setDifference(e.target.checked)}
                    />
                    Difference
                  </label>
                </>
              ) : null}
              {reprojection !== null ? (
                <label title={orbit ? 'Turn Orbit off: the reprojection lines up only at the camera' : 'Each 3D joint drawn into the frame against the 2D landmark the frame shows'}>
                  <input
                    type="checkbox"
                    checked={showReprojection}
                    disabled={orbit}
                    onChange={(e) => setShowReprojection(e.target.checked)}
                  />
                  Reprojection
                </label>
              ) : null}
              <label title="The calibration's lens distortion, applied after rendering">
                <input type="checkbox" checked={lens} onChange={(e) => setLens(e.target.checked)} />
                Lens
              </label>
              <label title="Orbit from the recording camera; turn off to go back to its exact view">
                <input type="checkbox" checked={orbit} onChange={(e) => setOrbit(e.target.checked)} />
                Orbit
              </label>
            </>
          ) : worldCamera !== null ? (
            <label>
              <input type="checkbox" checked={showCamera} onChange={(e) => setShowCamera(e.target.checked)} />
              Recording camera
            </label>
          ) : null}
        </div>
      </div>
    </div>
  );
}
