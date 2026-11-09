import { Html } from '@react-three/drei';
import { Pitch } from './Pitch';
import { Goal } from './Goal';
import { Player, DEFAULT_PLAYER_HEIGHT } from './Player';
import { Ball } from './Ball';
import type { PitchDimensions } from './pitch-dimensions';
import type { MockPlayer } from './mock-scene';
import { formatCoordinates, type DisplayOptions, type TeamColors } from './display-options';

/**
 * Scene contents: pitch, goals, players, ball and their optional labels.
 * The camera, lights, offside plane and HUD are composed by the Viewer.
 * All positions are world metres (Y-up, origin at a goal-line corner).
 */
export interface SceneProps {
  readonly dimensions: PitchDimensions;
  readonly players: readonly MockPlayer[];
  readonly hiddenPlayerIds: ReadonlySet<string>;
  readonly ballPosition: [number, number, number];
  readonly teamColors: TeamColors;
  readonly options: DisplayOptions;
}

/** Labels sit this far above the top of a player's head, in metres. */
const LABEL_CLEARANCE = 0.45;

function SceneLabel({
  position,
  title,
  coordinates,
}: {
  readonly position: [number, number, number];
  readonly title?: string;
  readonly coordinates?: [number, number, number];
}) {
  return (
    // zIndexRange keeps labels below the HUD panels (z-index 20 in App.css).
    <Html position={position} center zIndexRange={[10, 0]} pointerEvents="none">
      <div className="scene-label">
        {title ? <span className="scene-label__id">{title}</span> : null}
        {coordinates ? (
          <span className="scene-label__coords">{formatCoordinates(coordinates)}</span>
        ) : null}
      </div>
    </Html>
  );
}

export function Scene({
  dimensions,
  players,
  hiddenPlayerIds,
  ballPosition,
  teamColors,
  options,
}: SceneProps) {
  const showPlayerLabels = options.showPlayerIds || options.showCoordinates;
  const visiblePlayers = players.filter((p) => !hiddenPlayerIds.has(p.id));

  return (
    <>
      <Pitch dimensions={dimensions} showMarkings={options.showMarkings} />
      {options.showGoals ? (
        <>
          <Goal dimensions={dimensions} end="near" />
          <Goal dimensions={dimensions} end="far" />
        </>
      ) : null}

      {visiblePlayers.map((p) => (
        <group key={p.id}>
          <Player
            position={p.position}
            rotation={p.rotation}
            pose={p.pose}
            teamColor={teamColors[p.team]}
          />
          {showPlayerLabels ? (
            <SceneLabel
              position={[
                p.position[0],
                DEFAULT_PLAYER_HEIGHT + LABEL_CLEARANCE,
                p.position[2],
              ]}
              title={options.showPlayerIds ? p.label : undefined}
              // Coordinates are the player's ground-contact point.
              coordinates={options.showCoordinates ? p.position : undefined}
            />
          ) : null}
        </group>
      ))}

      {options.showBall ? (
        <>
          <Ball position={ballPosition} />
          {options.showCoordinates ? (
            <SceneLabel
              position={[ballPosition[0], ballPosition[1] + 0.6, ballPosition[2]]}
              title="Ball"
              coordinates={ballPosition}
            />
          ) : null}
        </>
      ) : null}
    </>
  );
}
