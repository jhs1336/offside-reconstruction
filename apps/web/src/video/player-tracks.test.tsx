import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import type { Detection } from '../detection/detection-api';
import {
  observationsByPts,
  personUnder,
  trackColour,
  tracksVersion,
  type FrameDetection,
  type PlayerTrackStatus,
  type PlayerTracking,
  type TrackObservation,
} from './player-tracks-api';
import { PlayerTrackOverlay } from './PlayerTrackOverlay';
import { PlayerTrackPanel } from './PlayerTrackPanel';
import type { TracksCorrection } from './TrackCorrectionSection';

const detection = (x: number): Detection =>
  ({
    id: 'det_000',
    class_name: 'player',
    confidence: 0.9,
    model_label: 'player',
    class_scores: { player: 0.9 },
    box: { x_min: x, y_min: 100, x_max: x + 30, y_max: 180 },
    mask: null,
  }) as unknown as Detection;

const observation = (trackId: number, frame: number): TrackObservation => ({
  track_id: trackId,
  frame_index: frame,
  pts: frame * 40,
  time_s: frame / 25,
  detection: detection(100 * trackId + frame),
});

const RESULT: PlayerTracking = {
  schema_version: 1,
  created_at: '2026-11-26T12:00:00Z',
  tracker: { name: 'botsort', settings: {} },
  detector: {} as PlayerTracking['detector'],
  width: 1280,
  height: 720,
  frames: [10, 11, 12].map((i) => ({
    frame_index: i,
    pts: i * 40,
    time_s: i / 25,
    detections: 2,
    tracked: i === 12 ? 1 : 2,
    camera_motion: true,
    reset: false,
  })),
  tracks: [1, 2].map((id) => ({
    track_id: id,
    class_name: id === 2 ? 'referee' : 'player',
    class_votes: {},
    first_frame_index: 10,
    last_frame_index: id === 2 ? 11 : 12,
    first_time_s: 0.4,
    last_time_s: 0.48,
    observations: id === 2 ? 2 : 3,
    missing_frames: 0,
    mean_confidence: 0.9,
  })),
  observations: [observation(1, 10), observation(2, 10), observation(1, 11), observation(2, 11), observation(1, 12)],
  warnings: ['The picture cut to another view 1 time; track IDs start afresh after each cut.'],
  elapsed_s: 3,
};

const DONE: PlayerTrackStatus = {
  state: 'done',
  progress: null,
  error: null,
  record: {
    schema_version: 1,
    incident_id: 'inc_1',
    created_at: '2026-11-26T12:00:00Z',
    video_id: 'vid',
    request: { video_id: 'vid', before_s: 4, after_s: 4, tracker: 'botsort' },
    incident_frame_index: 11,
    cuts: null,
    result: RESULT,
  },
};

describe('player tracks', () => {
  it('groups observations by frame and colours each track the same way every time', () => {
    const byPts = observationsByPts(RESULT);
    expect(byPts.get(400)?.map((o) => o.track_id)).toEqual([1, 2]);
    expect(byPts.get(480)?.map((o) => o.track_id)).toEqual([1]);
    expect(trackColour(7)).toBe(trackColour(7));
    expect(trackColour(1)).not.toBe(trackColour(2));
  });

  it('draws each tracked person with their ID', () => {
    render(<PlayerTrackOverlay observations={observationsByPts(RESULT).get(400) ?? []} width={1280} height={720} />);
    const boxes = screen.getAllByTestId('player-track-box');
    expect(boxes.map((b) => b.getAttribute('data-track'))).toEqual(['1', '2']);
    expect(boxes[1].textContent).toBe('2');
  });

  it('lists the tracks in the frame on screen and starts tracking with the chosen tracker', () => {
    const onTrack = vi.fn();
    render(
      <PlayerTrackPanel
        status={DONE}
        error={null}
        canTrack
        onTrack={onTrack}
        showTracks
        onShowTracks={() => undefined}
        observations={observationsByPts(RESULT).get(440) ?? []}
      />,
    );
    expect(screen.getByText('BoT-SORT', { selector: 'dd' })).toBeTruthy();
    expect(screen.getByText(/2 people, 5 observations/)).toBeTruthy();
    expect(screen.getByLabelText('Tracks in this frame').children).toHaveLength(2);
    expect(screen.getByText(/track IDs start afresh/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText(/Tracker/), { target: { value: 'bytetrack' } });
    fireEvent.click(screen.getByRole('button', { name: 'Track again' }));
    expect(onTrack).toHaveBeenCalledWith('bytetrack');
  });

  it('shows progress while running and says when a frame is outside the window', () => {
    const { rerender } = render(
      <PlayerTrackPanel
        status={{ state: 'running', progress: { done: 40, total: 201 }, error: null, record: null }}
        error={null}
        canTrack
        onTrack={() => undefined}
        showTracks
        onShowTracks={() => undefined}
        observations={null}
      />,
    );
    expect(screen.getByText(/40 of 201 frames/)).toBeTruthy();
    expect(screen.queryByRole('button')).toBeNull();
    rerender(
      <PlayerTrackPanel
        status={DONE}
        error={null}
        canTrack
        onTrack={() => undefined}
        showTracks
        onShowTracks={() => undefined}
        observations={null}
      />,
    );
    expect(screen.getByText('This frame is outside the tracked window.')).toBeTruthy();
  });

  it('picks the smallest box under the cursor, tracked or not', () => {
    const tracked = observationsByPts(RESULT).get(400) ?? [];
    const stray: FrameDetection = {
      frame_index: 10,
      pts: 400,
      time_s: 0.4,
      detection: { ...detection(115), id: 'det_009', box: { x_min: 115, y_min: 120, x_max: 125, y_max: 150 } },
    };
    expect(personUnder(tracked, [stray], { x: 120, y: 130 })).toMatchObject({ detectionId: 'det_009', trackId: null });
    expect(personUnder(tracked, [stray], { x: 112, y: 170 })).toMatchObject({ trackId: 1, frameIndex: 10 });
    expect(personUnder(tracked, [stray], { x: 5, y: 5 })).toBeNull();
    render(<PlayerTrackOverlay observations={tracked} untracked={[stray]} picked="det_009" width={1280} height={720} />);
    expect(screen.getByTestId('untracked-box').textContent).toBe('no track');
  });

  it('corrects the track of a picked person from that frame on, and undoes', () => {
    const onApply = vi.fn();
    const onUndoLast = vi.fn();
    const correction: TracksCorrection = {
      editing: true,
      onEditing: () => undefined,
      picked: { frameIndex: 10, detectionId: 'det_000', trackId: 1, box: detection(100).box },
      onClear: () => undefined,
      busy: false,
      error: null,
      count: 2,
      onApply,
      onUndoLast,
      onUndoAll: () => undefined,
    };
    render(
      <PlayerTrackPanel
        status={DONE}
        error={null}
        canTrack
        onTrack={() => undefined}
        showTracks
        onShowTracks={() => undefined}
        observations={observationsByPts(RESULT).get(400) ?? []}
        correction={correction}
      />,
    );
    const select = screen.getByLabelText('Track the person belongs to') as HTMLSelectElement;
    expect([...select.options].map((o) => o.value)).toEqual(['', '2', 'new', 'none']);
    const apply = screen.getByRole('button', { name: 'Correct' }) as HTMLButtonElement;
    expect(apply.disabled).toBe(true);
    fireEvent.change(select, { target: { value: '2' } });
    fireEvent.click(apply);
    expect(onApply).toHaveBeenCalledWith('assign', 2, 'forward');
    fireEvent.click(screen.getByLabelText('This frame only'));
    fireEvent.change(select, { target: { value: 'new' } });
    fireEvent.click(apply);
    expect(onApply).toHaveBeenLastCalledWith('new', null, 'frame');
    expect(screen.getByText(/2 corrections/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Undo last' }));
    expect(onUndoLast).toHaveBeenCalled();
  });

  it('versions the tracks by run and correction', () => {
    const record = DONE.record!;
    expect(tracksVersion(record)).toBe('2026-11-26T12:00:00Z|');
    expect(tracksVersion({ ...record, corrected_at: '2026-11-27T08:00:00Z' })).toBe(
      '2026-11-26T12:00:00Z|2026-11-27T08:00:00Z',
    );
    expect(tracksVersion(null)).toBeNull();
  });
});
