import { useCallback, useMemo, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import {
  GizmoHelper,
  GizmoViewport,
  PerspectiveCamera,
} from '@react-three/drei';
import { Scene } from './Scene';
import { OffsidePlane } from './OffsidePlane';
import { CameraRig } from './CameraRig';
import { DisplayPanel } from './DisplayPanel';
import type { CameraView, ViewRequest } from './camera-presets';
import { DEFAULT_PITCH } from './pitch-dimensions';
import { buildMockPlayers, mockBallPosition } from './mock-scene';
import {
  DEFAULT_DISPLAY_OPTIONS,
  DEFAULT_TEAM_COLORS,
  type DisplayOptions,
  type TeamColors,
} from './display-options';

/**
 * Viewer composes the 3D scene with the HUD controls:
 *   - Camera presets (default, top-down, sideline, offside-analysis) and Reset
 *   - Orbit controls (always on: drag = orbit, wheel = zoom, right-drag = pan)
 *   - Slider for the offside plane X position in metres
 *   - Display panel: player/ball/pitch/goal/plane visibility, labels, team colours
 *
 * All display state is cosmetic and lives here; the scene data (players,
 * ball) is passed down unchanged.
 */
export function Viewer({ active = true }: { readonly active?: boolean }) {
  const pitch = DEFAULT_PITCH;
  const centreX = pitch.length / 2;

  const players = useMemo(() => buildMockPlayers(pitch), [pitch]);
  const ballPosition = useMemo(() => mockBallPosition(pitch), [pitch]);

  const [options, setOptions] = useState<DisplayOptions>(DEFAULT_DISPLAY_OPTIONS);
  const [hiddenPlayerIds, setHiddenPlayerIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [teamColors, setTeamColors] = useState<TeamColors>(DEFAULT_TEAM_COLORS);

  const updateOptions = useCallback(
    (patch: Partial<DisplayOptions>) => setOptions((prev) => ({ ...prev, ...patch })),
    [],
  );

  const [offsideX, setOffsideX] = useState(centreX);
  const [request, setRequest] = useState<ViewRequest>({
    view: 'default',
    nonce: 0,
  });
  const applyView = useCallback(
    (view: CameraView, offsideOverride?: number) => {
      setRequest((prev) => ({
        view,
        nonce: prev.nonce + 1,
        offsideX: offsideOverride ?? offsideX,
      }));
    },
    [offsideX],
  );

  const handleSlider = useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const value = Number(event.target.value);
      setOffsideX(value);
      if (request.view === 'offside') {
        // Keep the offside preset tracking the slider while it's active.
        setRequest((prev) => ({ ...prev, nonce: prev.nonce + 1, offsideX: value }));
      }
    },
    [request.view],
  );

  const reset = useCallback(() => applyView('default'), [applyView]);

  return (
    <div className="viewer">
      {/* Stop rendering while the viewer is hidden behind another view. */}
      <Canvas shadows dpr={[1, 2]} frameloop={active ? 'always' : 'never'}>
        <PerspectiveCamera
          makeDefault
          fov={45}
          near={0.1}
          far={1000}
          position={[centreX, 55, pitch.width + 60]}
        />
        <color attach="background" args={['#0b1020']} />

        <ambientLight intensity={0.5} />
        <directionalLight
          position={[centreX + 40, 80, pitch.width / 2 - 80]}
          intensity={1.1}
          castShadow
          shadow-mapSize-width={2048}
          shadow-mapSize-height={2048}
          shadow-camera-left={-80}
          shadow-camera-right={80}
          shadow-camera-top={80}
          shadow-camera-bottom={-80}
          shadow-camera-near={1}
          shadow-camera-far={300}
        />

        <Scene
          dimensions={pitch}
          players={players}
          hiddenPlayerIds={hiddenPlayerIds}
          ballPosition={ballPosition}
          teamColors={teamColors}
          options={options}
        />
        {options.showOffsidePlane ? (
          <OffsidePlane
            dimensions={pitch}
            x={offsideX}
            showGroundMarker={options.showOffsideMarker}
          />
        ) : null}

        <CameraRig dimensions={pitch} request={request} />

        <GizmoHelper alignment="bottom-right" margin={[72, 72]}>
          <GizmoViewport
            axisColors={['#ef5350', '#66bb6a', '#42a5f5']}
            labelColor="#0b1020"
          />
        </GizmoHelper>
      </Canvas>

      <div className="viewer__hud viewer__hud--top" aria-live="polite">
        <strong>Offside Reconstruction</strong>
        <span>Drag to orbit · scroll to zoom · right-drag to pan</span>
        <span className="viewer__scale">
          Pitch {pitch.length} × {pitch.width} m · Y-up metres
        </span>
      </div>

      <DisplayPanel
        players={players}
        hiddenPlayerIds={hiddenPlayerIds}
        onHiddenPlayerIdsChange={setHiddenPlayerIds}
        options={options}
        onOptionsChange={updateOptions}
        teamColors={teamColors}
        onTeamColorsChange={setTeamColors}
      />

      <div className="viewer__hud viewer__hud--bottom" role="group" aria-label="Camera presets">
        <button type="button" onClick={reset}>Reset</button>
        <button type="button" onClick={() => applyView('top')}>Top-down</button>
        <button type="button" onClick={() => applyView('sideline')}>Sideline</button>
        <button type="button" onClick={() => applyView('offside', offsideX)}>Offside view</button>
      </div>

      <div className="viewer__slider" role="group" aria-label="Offside plane position">
        <label htmlFor="offside-x">Offside plane X</label>
        <input
          id="offside-x"
          type="range"
          min={0}
          max={pitch.length}
          step={0.01}
          value={offsideX}
          onChange={handleSlider}
        />
        <output htmlFor="offside-x">{offsideX.toFixed(2)} m</output>
      </div>
    </div>
  );
}
