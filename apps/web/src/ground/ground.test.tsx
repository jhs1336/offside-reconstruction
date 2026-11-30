import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { PlayerTrackPanel, type TracksGround } from '../video/PlayerTrackPanel';
import type { PlayerTrackStatus } from '../video/player-tracks-api';
import { countByMethod, formatPitch, positionsByFrame, type GroundPosition, type TrackGroundPositions } from './ground-api';
import { GroundOverlay } from './GroundOverlay';
import { GroundSummary } from './GroundSummary';

function position(over: Partial<GroundPosition> = {}): GroundPosition {
  return {
    id: 'det_000',
    method: 'feet',
    image: [100, 200],
    pitch_m: [52.34, 30.06],
    covariance_m2: [
      [0.01, 0],
      [0, 0.04],
    ],
    uncertainty_m: 0.2,
    confidence: 'high',
    feet_count: 2,
    feet: [
      { side: 'left', keypoints: ['l_calc'], image: [97, 200], pitch_m: [52.2, 30], world_m: null, planted: null, height_m: null },
      { side: 'right', keypoints: ['r_calc'], image: [103, 200], pitch_m: [52.5, 30.1], world_m: null, planted: null, height_m: null },
    ],
    airborne: null,
    airborne_height_m: null,
    notes: [],
    ...over,
  };
}

const AIR = position({
  id: 'det_001',
  method: 'temporal',
  confidence: 'medium',
  airborne: true,
  airborne_height_m: 0.41,
  feet: [
    { side: 'left', keypoints: ['l_calc'], image: [97, 180], pitch_m: [52, 30], world_m: [52, 0.41, 30], planted: false, height_m: 0.41 },
  ],
  feet_count: 1,
});

describe('ground positions', () => {
  it('formats and groups positions', () => {
    expect(formatPitch(position())).toBe('x 52.3, z 30.1 m ±0.20');
    expect(countByMethod([position(), position(), AIR])).toEqual(
      new Map([
        ['feet', 2],
        ['temporal', 1],
      ]),
    );
    const result = {
      positions: [
        { track_id: 3, frame_index: 10, time_s: 0.4, position: position() },
        { track_id: 4, frame_index: 10, time_s: 0.4, position: AIR },
        { track_id: 3, frame_index: 11, time_s: 0.44, position: position() },
      ],
    } as unknown as TrackGroundPositions;
    const byFrame = positionsByFrame(result);
    expect(byFrame.get(10)?.get(4)?.airborne).toBe(true);
    expect(byFrame.get(11)?.size).toBe(1);
    expect(positionsByFrame(null).size).toBe(0);
  });

  it('draws a ring per person, a dot per foot, and the height of a jump', () => {
    render(
      <GroundOverlay
        width={1920}
        height={1080}
        positions={[
          { key: 'a', position: position() },
          { key: 'b', position: AIR, label: '7' },
        ]}
      />,
    );
    const drawn = screen.getAllByTestId('ground-position');
    expect(drawn).toHaveLength(2);
    expect(drawn[1]).toHaveAttribute('data-airborne', 'true');
    expect(within(drawn[0]).getAllByTestId('ground-foot')).toHaveLength(2);
    // A lifted foot is hollow.
    expect(within(drawn[1]).getByTestId('ground-foot')).toHaveAttribute('fill', 'none');
    expect(drawn[1]).toHaveTextContent('7 ↑0.41 m');
  });

  it('lists each person with how their position was found', () => {
    render(
      <GroundSummary
        positions={[
          { key: 'a', label: 'det_000', position: position() },
          { key: 'b', label: 'det_001', position: AIR },
          { key: 'c', label: 'det_002', position: position({ method: 'box', confidence: 'low', feet: [], feet_count: 0 }) },
        ]}
      />,
    );
    expect(screen.getByLabelText('Ground position methods')).toHaveTextContent(
      '1 from the feet, 1 filled along the track, 1 from the box bottom',
    );
    const items = within(screen.getByRole('list', { name: 'Ground positions' })).getAllByRole('listitem');
    expect(items[1]).toHaveTextContent('airborne 0.41 m up');
    expect(items[2]).toHaveTextContent('(box bottom)');
  });

  it('shows the jumps and this frame’s positions in the tracking panel', () => {
    const status = {
      state: 'done',
      record: {
        cuts: null,
        result: {
          tracker: { name: 'botsort', settings: {} },
          frames: [{ frame_index: 10, pts: 10, time_s: 0.4, detections: 1, tracked: 1, camera_motion: false }],
          tracks: [],
          observations: [],
          warnings: [],
        },
      },
    } as unknown as PlayerTrackStatus;
    const ground: TracksGround = {
      result: {
        schema_version: 1,
        created_at: '',
        calibrated_frames: 1,
        frames: 1,
        positions: [{ track_id: 4, frame_index: 10, time_s: 0.4, position: AIR }],
        airborne: [
          {
            track_id: 4,
            take_off_frame: 8,
            landing_frame: 21,
            duration_s: 0.52,
            peak_height_m: 0.41,
            take_off_m: [50, 30],
            landing_m: [51, 30],
          },
        ],
        warnings: [],
      },
      reason: null,
      busy: false,
      error: null,
      show: true,
      onShow: () => {},
      here: new Map([[4, AIR]]),
    };
    render(
      <PlayerTrackPanel
        status={status}
        error={null}
        canTrack
        onTrack={() => {}}
        showTracks
        onShowTracks={() => {}}
        observations={[]}
        ground={ground}
      />,
    );
    expect(screen.getByRole('list', { name: 'Jumps' })).toHaveTextContent('Track 4: frames 8–21 (0.52 s), feet up to 0.41 m');
    expect(screen.getByRole('list', { name: 'Ground positions in this frame' })).toHaveTextContent('4: x 52.3, z 30.1 m');
  });

  it('says what is missing before there are track positions', () => {
    const status = {
      state: 'done',
      record: { cuts: null, result: { tracker: { name: 'botsort', settings: {} }, frames: [], tracks: [], observations: [], warnings: [] } },
    } as unknown as PlayerTrackStatus;
    render(
      <PlayerTrackPanel
        status={status}
        error={null}
        canTrack
        onTrack={() => {}}
        showTracks
        onShowTracks={() => {}}
        observations={null}
        ground={{ result: null, reason: 'Track the camera first.', busy: false, error: null, show: true, onShow: () => {}, here: null }}
      />,
    );
    expect(screen.getByLabelText('Ground positions of the tracks')).toHaveTextContent('Track the camera first.');
  });
});
