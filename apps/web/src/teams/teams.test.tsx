import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { Detection, DetectionRecord } from '../detection/detection-api';
import { DetectionView } from '../detection/DetectionView';
import { PlayerTrackOverlay } from '../video/PlayerTrackOverlay';
import { PlayerTrackPanel, type TracksTeams } from '../video/PlayerTrackPanel';
import type { PlayerTrackStatus, TrackObservation } from '../video/player-tracks-api';
import type { FrameTeamRecord, TeamClassification, TeamMember } from './teams-api';
import { changesTeam, membersByKey, teamAtFrame, teamLetter } from './teams-api';

const ID = 'inc_' + 'c'.repeat(32);
const INCIDENT = {
  schema_version: 1,
  id: ID,
  created_at: '2026-11-28T10:00:00Z',
  selection_method: 'manual_frame_selection',
  video: { file_name: 'match.mkv' },
  timing: { pts: 3003, time_s: 1, frame_index: 30 },
  frame_image: { width: 1280, height: 720, pixel_sha256: 'x' },
  annotations: { note: '', points: [], updated_at: '2026-11-28T10:00:00Z' },
};
const SUMMARY = {
  id: ID,
  created_at: '2026-11-28T10:00:00Z',
  file_name: 'match.mkv',
  pts: 3003,
  time_s: 1,
  frame_index: 30,
  note_preview: '',
  point_count: 0,
};

const det = (id: string, cls: Detection['class_name'], x: number): Detection => ({
  id,
  class_name: cls,
  confidence: 0.9,
  model_label: cls,
  box: { x_min: x, y_min: 100, x_max: x + 20, y_max: 160 },
  mask: null,
  mask_source: null,
  mask_match_iou: null,
  source: 'automatic',
});

function detections(): DetectionRecord {
  return {
    schema_version: 1,
    incident_id: ID,
    created_at: '2026-11-28T11:00:00Z',
    frame: { pts: 3003, time_exact: '1/1', frame_index: 30, pixel_sha256: 'x' },
    result: {
      schema_version: 2,
      created_at: '2026-11-28T11:00:00Z',
      image: { width: 1280, height: 720, pixel_sha256: 'x', coordinate_frame: 'source_pixels_top_left' },
      detector: {
        name: 'rf-detr',
        package: 'rfdetr',
        package_version: '1',
        device: 'cpu',
        models: [],
        keep_threshold: 0.15,
        thresholds: { player: 0.5, goalkeeper: 0.4, referee: 0.5, ball: 0.3 },
        classes: ['player', 'goalkeeper', 'referee', 'other_person', 'ball'],
      },
      detections: [det('det_000', 'player', 100), det('det_001', 'player', 300), det('det_002', 'goalkeeper', 500)],
      warnings: [],
      elapsed_s: 0.1,
    },
  };
}

const member = (key: string, team: 0 | 1 | null, extra: Partial<TeamMember> = {}): TeamMember => ({
  key,
  class_name: 'player',
  team,
  source: 'automatic',
  automatic_team: team,
  reason: null,
  margin: team === null ? null : 0.6,
  uncertain: false,
  distances: null,
  fitted: true,
  colour: team === 0 ? '#dd2222' : '#2233cc',
  ...extra,
});

function classification(members: TeamMember[]): TeamClassification {
  return {
    schema_version: 1,
    created_at: '2026-11-28T11:00:01Z',
    method: { features: 'clothing colour', clustering: 'k-means', masked: 0 },
    teams: [
      { team: 0, label: 'Team A', colour: '#dd2222', members: members.filter((m) => m.team === 0).length, fitted: 1 },
      { team: 1, label: 'Team B', colour: '#2233cc', members: members.filter((m) => m.team === 1).length, fitted: 1 },
    ],
    members,
    separation: 0.7,
    one_kit: false,
    warnings: [],
    elapsed_s: 0.01,
  };
}

function frameTeams(members: TeamMember[]): FrameTeamRecord {
  return {
    schema_version: 1,
    incident_id: ID,
    created_at: '2026-11-28T11:00:01Z',
    detections_created_at: '2026-11-28T11:00:00Z',
    detections_corrected_at: null,
    pixel_sha256: 'x',
    corrected_at: null,
    result: classification(members),
  };
}

const AUTOMATIC = [
  member('det_000', 0),
  member('det_001', 1, { uncertain: true, margin: 0.05 }),
  member('det_002', null, { class_name: 'goalkeeper', automatic_team: null, reason: 'goalkeeper', fitted: false }),
];

let calls: string[] = [];
let bodies: unknown[] = [];

function mockApi(teamState: 'none' | 'current' | 'stale') {
  calls = [];
  bodies = [];
  let teams = frameTeams(AUTOMATIC);
  const reply = (body: unknown, code = 200) => ({ ok: code < 400, status: code, statusText: '', json: async () => body });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${String(input).split('?')[0]}`;
      calls.push(key);
      const change = /^(PUT|DELETE) \/api\/incidents\/[^/]+\/teams\/members\/([^/]+)$/.exec(key);
      if (change) {
        const body = init?.body ? (JSON.parse(String(init.body)) as { team: 0 | 1 | null }) : null;
        bodies.push(body);
        teams = frameTeams(
          teams.result.members.map((m) =>
            m.key !== change[2]
              ? m
              : body === null
                ? { ...m, team: m.automatic_team, source: 'automatic' }
                : { ...m, team: body.team, source: 'corrected' },
          ),
        );
        return reply(teams);
      }
      switch (key) {
        case 'GET /api/detection':
        case 'POST /api/detection/warm-up':
          return reply({ available: true, model: 'roles', roles: true, loaded: true, message: null });
        case 'GET /api/incidents':
          return reply([SUMMARY]);
        case `GET /api/incidents/${ID}`:
          return reply(INCIDENT);
        case `GET /api/incidents/${ID}/detection`:
          return reply(detections());
        case `GET /api/incidents/${ID}/teams`:
          return reply(teamState === 'none' ? { state: 'none', record: null } : { state: teamState, record: teams });
        case `POST /api/incidents/${ID}/teams`:
          return reply(teams);
        default:
          return reply({ detail: `unexpected ${key}` }, 500);
      }
    }),
  );
}

class LoadingImage {
  onload: (() => void) | null = null;
  set src(_value: string) {
    queueMicrotask(() => this.onload?.());
  }
}

beforeEach(() => {
  vi.stubGlobal('Image', LoadingImage);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function openIncident() {
  fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
  await screen.findByRole('list', { name: 'Teams' });
}

describe('teams helpers', () => {
  it('names teams by letter and finds members by key', () => {
    expect(teamLetter(0)).toBe('A');
    expect(teamLetter(1)).toBe('B');
    expect(teamLetter(null)).toBe('–');
    expect(membersByKey(classification(AUTOMATIC)).get('det_001')?.team).toBe(1);
    expect(membersByKey(null).size).toBe(0);
  });

  it("gives a track's team frame by frame from its segments, unless set by hand", () => {
    const switching = member('7', 0, {
      segments: [
        { first_frame: 10, last_frame: 40, team: 0 },
        { first_frame: 44, last_frame: 90, team: 1 },
      ],
    });
    expect(changesTeam(switching)).toBe(true);
    expect([5, 10, 40, 42, 44, 90, 99].map((f) => teamAtFrame(switching, f))).toEqual([0, 0, 0, 0, 1, 1, 1]);
    const set = { ...switching, source: 'corrected' as const, team: 1 as const };
    expect(teamAtFrame(set, 20)).toBe(1);
    expect(changesTeam(member('8', 1))).toBe(false);
  });
});

describe('teams in the detection view', () => {
  it('classifies the teams when the detections have none, and shows them', async () => {
    mockApi('none');
    render(<DetectionView />);
    await openIncident();
    expect(calls).toContain(`POST /api/incidents/${ID}/teams`);
    const kits = screen.getByRole('list', { name: 'Teams' });
    expect(within(kits).getByText(/Team A/)).toHaveTextContent('Team A: 1');
    expect(within(kits).getByText(/Team B/)).toHaveTextContent('Team B: 1');
    expect(screen.getByRole('note', { name: 'Team classification' })).toHaveTextContent('1 player is a close call');
    expect(screen.getByRole('columnheader', { name: 'Team' })).toBeInTheDocument();
    // Labels on the frame carry the team, with ? for a close call.
    expect(screen.getByText(/player 0\.90 · B\?/)).toBeInTheDocument();
  });

  it('uses saved teams of the current detections without classifying again', async () => {
    mockApi('current');
    render(<DetectionView />);
    await openIncident();
    expect(calls).not.toContain(`POST /api/incidents/${ID}/teams`);
  });

  it('classifies again when the saved teams are of older detections', async () => {
    mockApi('stale');
    render(<DetectionView />);
    await openIncident();
    await waitFor(() => expect(calls).toContain(`POST /api/incidents/${ID}/teams`));
  });

  it('sets a team with a click on the person, and goes back to automatic', async () => {
    mockApi('current');
    render(<DetectionView />);
    await openIncident();
    const frame = document.querySelector('.frame-viewport') as HTMLElement;
    vi.spyOn(frame, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, width: 640, height: 360, right: 640, bottom: 360, x: 0, y: 0, toJSON: () => ({}),
    });
    const click = (x: number, y: number) => {
      fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
      fireEvent.pointerUp(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
    };
    // The goalkeeper det_002 spans x 500-520: screen x 255.
    click(255, 65);
    const menu = await screen.findByRole('dialog', { name: 'Role of det_002' });
    const group = within(menu).getByRole('group', { name: 'Team of det_002' });
    expect(within(group).getByRole('button', { name: 'Neither' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(within(group).getByRole('button', { name: /Team A/ }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(calls).toContain(`PUT /api/incidents/${ID}/teams/members/det_002`);
    expect(bodies.at(-1)).toEqual({ team: 0 });
    const row = screen.getByRole('cell', { name: 'det_002' }).closest('tr') as HTMLElement;
    expect(row).toHaveTextContent('A ✎');

    click(255, 65);
    const again = await screen.findByRole('dialog', { name: 'Role of det_002' });
    expect(within(again).getByText(/Set by you \(automatic: no team\)/)).toBeInTheDocument();
    fireEvent.click(within(again).getByRole('button', { name: 'Back to automatic' }));
    await waitFor(() => expect(calls).toContain(`DELETE /api/incidents/${ID}/teams/members/det_002`));
    await waitFor(() => expect(row).not.toHaveTextContent('✎'));
  });
});

describe('teams of the tracks', () => {
  const observation = (trackId: number, x: number): TrackObservation => ({
    track_id: trackId,
    frame_index: 30,
    pts: 3003,
    time_s: 1,
    detection: det(`det_${trackId}`, 'player', x),
  });

  it('colours each tracked person by team when asked', () => {
    const members = membersByKey(
      classification([
        member('1', 1, {
          segments: [
            { first_frame: 0, last_frame: 20, team: 0 },
            { first_frame: 31, last_frame: 60, team: 1 },
          ],
        }),
        member('2', 1, { uncertain: true }),
        member('3', null, { reason: 'not_player' }),
      ]),
    );
    render(
      <PlayerTrackOverlay
        observations={[observation(1, 0), observation(2, 100), observation(3, 200)]}
        width={1280}
        height={720}
        teamOf={(id) => members.get(String(id))}
      />,
    );
    const boxes = screen.getAllByTestId('player-track-box');
    // Frame 30 is in track 1's first segment (team A), though most of the track is team B.
    expect(boxes.map((b) => b.getAttribute('data-team'))).toEqual(['0', '1', null]);
    expect(boxes[1]).toHaveTextContent('2 B?');
    expect(boxes[0].querySelector('rect')?.getAttribute('stroke')).toBe('#ffb000');
  });

  it('lists the tracks in the frame with their teams, and corrects one', () => {
    const result = classification([
      member('1', 0, {
        segments: [
          { first_frame: 0, last_frame: 35, team: 0 },
          { first_frame: 40, last_frame: 90, team: 1 },
        ],
      }),
      member('2', 1, { source: 'corrected', automatic_team: 0 }),
    ]);
    const onSet = vi.fn();
    const onReset = vi.fn();
    const teams: TracksTeams = {
      result,
      busy: false,
      error: null,
      colourByTeam: true,
      onColourByTeam: () => undefined,
      onSet,
      onReset,
    };
    const track = (id: number) => ({
      track_id: id,
      class_name: 'player' as const,
      class_votes: { player: 1 },
      first_frame_index: 10,
      last_frame_index: 50,
      first_time_s: 0.4,
      last_time_s: 2,
      observations: 41,
      missing_frames: 0,
      mean_confidence: 0.9,
    });
    const status = {
      state: 'done',
      progress: null,
      error: null,
      record: {
        schema_version: 1,
        incident_id: ID,
        created_at: '2026-11-28T12:00:00Z',
        video_id: 'v',
        request: { video_id: 'v', before_s: 4, after_s: 4, tracker: 'botsort' },
        incident_frame_index: 30,
        cuts: null,
        result: {
          schema_version: 1,
          created_at: '2026-11-28T12:00:00Z',
          tracker: { name: 'botsort', settings: {} },
          detector: detections().result.detector,
          width: 1280,
          height: 720,
          frames: [],
          tracks: [track(1), track(2)],
          observations: [observation(1, 0), observation(2, 100)],
          warnings: [],
          elapsed_s: 1,
        },
      },
    } as PlayerTrackStatus;
    render(
      <PlayerTrackPanel
        status={status}
        error={null}
        canTrack
        onTrack={() => undefined}
        showTracks
        onShowTracks={() => undefined}
        observations={[observation(1, 0), observation(2, 100)]}
        teams={teams}
      />,
    );
    const list = screen.getByRole('list', { name: 'Tracks in this frame' });
    expect(within(list).getByText(/team A/)).toHaveTextContent('(changes team)');
    expect(within(list).getByText(/team B ✎/)).toBeInTheDocument();
    const first = screen.getByRole('combobox', { name: 'Team of track 1' });
    expect(first).toHaveValue('auto');
    fireEvent.change(first, { target: { value: '1' } });
    expect(onSet).toHaveBeenCalledWith(1, 1);
    const second = screen.getByRole('combobox', { name: 'Team of track 2' });
    expect(second).toHaveValue('1');
    fireEvent.change(second, { target: { value: 'auto' } });
    expect(onReset).toHaveBeenCalledWith(2);
    fireEvent.change(first, { target: { value: 'none' } });
    expect(onSet).toHaveBeenCalledWith(1, null);
  });
});
