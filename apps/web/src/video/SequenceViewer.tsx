import { useEffect, useMemo, useState } from 'react';
import { ballByFrame, trailOf } from './ball-track-api';
import { BallTrackOverlay } from './BallTrackOverlay';
import { BallTrackPanel } from './BallTrackPanel';
import { trackedFrameAt } from './camera-track-api';
import { CameraTrackOverlay } from './CameraTrackOverlay';
import { CameraTrackPanel } from './CameraTrackPanel';
import { ContactStrip } from './ContactStrip';
import { FrameViewport, type ViewportMarker } from './FrameViewport';
import { IncidentDetails } from './IncidentDetails';
import { IncidentList } from './IncidentList';
import { PlayerTrackOverlay } from './PlayerTrackOverlay';
import { PlayerTrackPanel } from './PlayerTrackPanel';
import {
  observationsByPts,
  personUnder,
  tracksVersion,
  untrackedByPts,
  type PickedPerson,
} from './player-tracks-api';
import { ShotStrip } from './ShotStrip';
import { SequenceStatusMessage } from './SequenceStatusMessage';
import { incidentFrameUrl, type IncidentRecord } from './incidents-api';
import { isTyping } from './keys';
import { clampPosition, formatClock } from './timeline';
import { useBallTrack } from './use-ball-track';
import { useCameraTrack } from './use-camera-track';
import { useFrameBuffer } from './use-frame-buffer';
import { useIncidentSequence } from './use-incident-sequence';
import { usePlayerTracks } from './use-player-tracks';
import { membersByKey } from '../teams/teams-api';
import { useTrackTeams } from '../teams/use-teams';
import { GroundOverlay } from '../ground/GroundOverlay';
import { positionsByFrame } from '../ground/ground-api';
import { useTrackGround } from '../ground/use-ground-positions';
import '../ground/ground.css';
import './video.css';

const RADII = [3, 5, 10, 15, 25];

function markersOf(incident: IncidentRecord): ViewportMarker[] {
  return incident.annotations.points.map((p) => ({ id: p.id, label: p.label, x: p.x, y: p.y }));
}

function offsetText(offset: number): string {
  if (offset === 0) return 'Incident frame';
  return `${offset > 0 ? '+' : ''}${offset} frame${Math.abs(offset) === 1 ? '' : 's'}`;
}

/**
 * Inspect the frames around a stored incident. Frames are decoded from the
 * original video by PTS, and the reopened video is checked against the
 * stored frame before the sequence is shown. Once the camera is tracked
 * through the incident's shot, each frame can show the pitch drawn through
 * its own camera; once the people are tracked, each frame shows every
 * tracked person with their track ID; once the ball is tracked, each frame
 * shows the ball, marked as detected or only interpolated or predicted.
 */
export function SequenceViewer({ active = true }: { readonly active?: boolean }) {
  const { incident, video, timeline, verification, status, error, open } = useIncidentSequence();
  const [position, setPosition] = useState(0);
  const [radius, setRadius] = useState(10);
  const cameraTrack = useCameraTrack(incident?.id ?? null);
  const [showPitch, setShowPitch] = useState(true);
  const playerTracks = usePlayerTracks(incident?.id ?? null);
  const [showTracks, setShowTracks] = useState(true);
  const trackTeams = useTrackTeams(
    incident?.id ?? null,
    playerTracks.status?.record?.created_at ?? null,
    tracksVersion(playerTracks.status?.record),
  );
  // Correcting which track a person is on: clicking a box picks it.
  const [editingTracks, setEditingTracks] = useState(false);
  const [picked, setPicked] = useState<PickedPerson | null>(null);
  const [colourByTeam, setColourByTeam] = useState(true);
  const teamResult = trackTeams.record?.result ?? null;
  const trackMembers = useMemo(() => membersByKey(teamResult), [teamResult]);
  const [showGround, setShowGround] = useState(true);
  const ballTrack = useBallTrack(incident?.id ?? null);
  const [showBall, setShowBall] = useState(true);
  const [showBallCandidates, setShowBallCandidates] = useState(false);

  const loaded =
    status === 'ready' && incident !== null && video !== null && timeline !== null
      ? { incident, video, timeline }
      : null;
  const centre = loaded ? (loaded.timeline.positionOf.get(loaded.incident.timing.pts) ?? null) : null;
  const count = loaded?.timeline.pts.length ?? 0;

  // Jump to the incident frame each time a sequence finishes loading.
  const sequenceKey = loaded ? `${loaded.incident.id}:${loaded.video.id}` : null;
  const [positionedFor, setPositionedFor] = useState<string | null>(null);
  if (sequenceKey !== positionedFor) {
    setPositionedFor(sequenceKey);
    if (centre !== null) setPosition(centre);
  }

  const { shown, error: frameError } = useFrameBuffer({
    videoId: loaded?.video.id ?? null,
    timeline: loaded?.timeline ?? null,
    position,
    playing: false,
  });

  const isLoaded = loaded !== null;
  useEffect(() => {
    if (!active || !isLoaded) return;
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        const delta = event.key === 'ArrowLeft' ? -1 : 1;
        setPosition((p) => clampPosition(p + delta, count));
      } else if (event.key === 'Home' && centre !== null) {
        event.preventDefault();
        setPosition(centre);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [active, isLoaded, count, centre]);

  const trackRecord = cameraTrack.status?.record ?? null;
  const track = trackRecord?.track.status === 'ok' ? trackRecord.track : null;
  const currentPts = loaded ? loaded.timeline.pts[position] : null;
  const trackedFrame = track !== null && currentPts !== null ? trackedFrameAt(track, currentPts) : null;
  const pitchOverlay =
    showPitch && trackRecord !== null && trackedFrame !== null && shown?.position === position && loaded ? (
      <CameraTrackOverlay
        incidentId={loaded.incident.id}
        trackKey={trackRecord.created_at}
        pts={trackedFrame.pts}
        width={loaded.video.details?.width ?? loaded.incident.frame_image.width}
        height={loaded.video.details?.height ?? loaded.incident.frame_image.height}
      />
    ) : undefined;

  const tracking = playerTracks.status?.record?.result ?? null;
  const byPts = useMemo(() => (tracking ? observationsByPts(tracking) : null), [tracking]);
  const inWindow =
    tracking !== null && currentPts !== null ? tracking.frames.some((f) => f.pts === currentPts) : false;
  const frameObservations = byPts !== null && inWindow && currentPts !== null ? (byPts.get(currentPts) ?? []) : null;
  const untrackedPts = useMemo(() => (tracking ? untrackedByPts(tracking) : null), [tracking]);
  const frameUntracked =
    untrackedPts !== null && inWindow && currentPts !== null ? (untrackedPts.get(currentPts) ?? []) : null;
  const tracksKey = tracksVersion(playerTracks.status?.record);
  const trackGround = useTrackGround(
    incident?.id ?? null,
    tracksKey !== null && trackRecord !== null ? `${tracksKey}|${trackRecord.created_at}` : null,
  );
  const groundByFrame = useMemo(() => positionsByFrame(trackGround.record?.result), [trackGround.record]);
  const currentFrameIndex =
    tracking !== null && currentPts !== null ? (tracking.frames.find((f) => f.pts === currentPts)?.frame_index ?? null) : null;
  const frameGround = currentFrameIndex !== null ? groundByFrame.get(currentFrameIndex) : undefined;
  const groundOverlay =
    showGround && frameGround !== undefined && shown?.position === position && loaded ? (
      <GroundOverlay
        width={loaded.video.details?.width ?? loaded.incident.frame_image.width}
        height={loaded.video.details?.height ?? loaded.incident.frame_image.height}
        positions={[...frameGround].map(([id, p]) => ({ key: String(id), position: p }))}
      />
    ) : undefined;
  const ballResult = ballTrack.status?.record?.result ?? null;
  const ballFrames = useMemo(() => (ballResult ? ballByFrame(ballResult) : null), [ballResult]);
  const ballFrameIndex =
    ballResult !== null && currentPts !== null
      ? (ballResult.frames.find((f) => f.pts === currentPts)?.frame_index ?? null)
      : null;
  const ballPoint = ballFrames !== null && ballFrameIndex !== null ? (ballFrames.points.get(ballFrameIndex) ?? null) : null;
  const ballCandidates =
    ballFrames !== null && ballFrameIndex !== null ? (ballFrames.candidates.get(ballFrameIndex)?.detections ?? []) : null;
  const ballOverlay =
    (showBall || showBallCandidates) && ballFrames !== null && ballFrameIndex !== null && shown?.position === position && loaded ? (
      <BallTrackOverlay
        point={showBall ? ballPoint : null}
        trail={showBall ? trailOf(ballFrames.points, ballFrameIndex) : []}
        candidates={showBallCandidates ? (ballCandidates ?? []) : undefined}
        width={loaded.video.details?.width ?? loaded.incident.frame_image.width}
        height={loaded.video.details?.height ?? loaded.incident.frame_image.height}
      />
    ) : undefined;
  const pickedHere = picked !== null && picked.frameIndex === currentFrameIndex ? picked : null;
  const pickable = editingTracks && frameObservations !== null && shown?.position === position;
  const personAt = (point: { x: number; y: number }) =>
    personUnder(frameObservations ?? [], frameUntracked ?? [], point);
  const tracksOverlay =
    (showTracks || editingTracks) && frameObservations !== null && shown?.position === position && loaded ? (
      <PlayerTrackOverlay
        observations={frameObservations}
        untracked={editingTracks ? (frameUntracked ?? []) : undefined}
        picked={pickedHere?.detectionId ?? null}
        width={loaded.video.details?.width ?? loaded.incident.frame_image.width}
        height={loaded.video.details?.height ?? loaded.incident.frame_image.height}
        teamOf={colourByTeam && teamResult !== null ? (id) => trackMembers.get(String(id)) : undefined}
      />
    ) : undefined;
  const overlay =
    pitchOverlay || tracksOverlay || groundOverlay || ballOverlay ? (
      <>
        {pitchOverlay}
        {tracksOverlay}
        {groundOverlay}
        {ballOverlay}
      </>
    ) : undefined;

  const atIncident =
    loaded !== null &&
    shown !== null &&
    shown.position === position &&
    shown.pts === loaded.incident.timing.pts;

  return (
    <section className="frame-tool" aria-label="Frame sequence viewer">
      <header className="frame-tool__header">
        <h1>Frame sequence</h1>
        <p className="frame-tool__hint">
          Stored incidents and the frames around them, decoded from the original video by PTS.
        </p>
      </header>
      <div className="frame-tool__body">
        <div className="frame-tool__main">
          <SequenceStatusMessage
            status={status}
            error={error}
            incident={incident}
            fileName={video?.file_name ?? incident?.video.file_name ?? null}
          />
          {status === 'unavailable' && incident !== null ? (
            <FrameViewport
              key={`stored:${incident.id}`}
              src={incidentFrameUrl(incident.id)}
              width={incident.frame_image.width}
              height={incident.frame_image.height}
              alt="Stored incident frame"
              markers={markersOf(incident)}
            />
          ) : null}
          {loaded !== null ? (
            <>
              <FrameViewport
                key={sequenceKey ?? undefined}
                src={shown?.url ?? null}
                width={loaded.video.details?.width ?? loaded.incident.frame_image.width}
                height={loaded.video.details?.height ?? loaded.incident.frame_image.height}
                alt={`Frame ${position + 1} of ${loaded.video.file_name}`}
                markers={atIncident ? markersOf(loaded.incident) : undefined}
                overlay={overlay}
                onPick={pickable ? (point) => setPicked(personAt(point)) : undefined}
                isClickable={pickable ? (point) => personAt(point) !== null : undefined}
              />
              <p className="frame-tool__status" aria-live="polite">
                {centre !== null ? `${offsetText(position - centre)} · ` : ''}
                {`Frame ${position + 1} of ${count} · ${formatClock(loaded.timeline.times[position])} · PTS ${loaded.timeline.pts[position]}`}
                {shown?.position === position ? '' : ' · loading…'}
              </p>
              {frameError ? <p className="frame-tool__error">{frameError}</p> : null}
              {track !== null ? (
                <ShotStrip
                  track={track}
                  current={position}
                  onPick={(frame) => setPosition(clampPosition(frame, count))}
                />
              ) : null}
              <div className="playback__buttons" role="group" aria-label="Sequence navigation">
                <button
                  type="button"
                  aria-label="Previous frame"
                  disabled={position <= 0}
                  onClick={() => setPosition((p) => clampPosition(p - 1, count))}
                >
                  ◀ 1
                </button>
                <button
                  type="button"
                  disabled={centre === null || position === centre}
                  onClick={() => {
                    if (centre !== null) setPosition(centre);
                  }}
                >
                  Incident frame
                </button>
                <button
                  type="button"
                  aria-label="Next frame"
                  disabled={position >= count - 1}
                  onClick={() => setPosition((p) => clampPosition(p + 1, count))}
                >
                  1 ▶
                </button>
                <label className="playback__speed">
                  Each side
                  <select value={radius} onChange={(event) => setRadius(Number(event.target.value))}>
                    {RADII.map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <p className="frame-tool__hint">
                ← → step one frame · Home returns to the incident frame · scroll to zoom
              </p>
              {centre !== null ? (
                <ContactStrip
                  videoId={loaded.video.id}
                  timeline={loaded.timeline}
                  centre={centre}
                  current={position}
                  radius={radius}
                  onPick={setPosition}
                />
              ) : (
                <p className="frame-tool__error">
                  The stored PTS is not in the reopened video, so the sequence cannot be centred
                  on it.
                </p>
              )}
            </>
          ) : null}
        </div>
        <aside className="frame-tool__side">
          <IncidentList
            active={active}
            selectedId={incident?.id ?? null}
            onOpen={(id) => void open(id)}
          />
          {incident !== null ? (
            <p className="frame-panel__note" role="note">
              Run the tracking in this order: the camera first, then the people, then the ball.
              The camera&apos;s shot cuts split the people&apos;s and ball&apos;s tracks, the
              people&apos;s ground positions need the camera, and the ball tracker leaves the
              people out. Run a later step again after re-running an earlier one.
            </p>
          ) : null}
          {incident !== null ? (
            <CameraTrackPanel
              status={cameraTrack.status}
              error={cameraTrack.error}
              canTrack={loaded !== null}
              onTrack={() => {
                if (loaded !== null) void cameraTrack.start({ video_id: loaded.video.id });
              }}
              showPitch={showPitch}
              onShowPitch={setShowPitch}
              frame={trackedFrame}
            />
          ) : null}
          {incident !== null ? (
            <PlayerTrackPanel
              status={playerTracks.status}
              error={playerTracks.error}
              canTrack={loaded !== null}
              onTrack={(tracker) => {
                if (loaded !== null) void playerTracks.start({ video_id: loaded.video.id, tracker });
              }}
              showTracks={showTracks}
              onShowTracks={setShowTracks}
              observations={frameObservations}
              teams={
                teamResult !== null
                  ? {
                      result: teamResult,
                      busy: trackTeams.busy,
                      error: trackTeams.error,
                      colourByTeam,
                      onColourByTeam: setColourByTeam,
                      onSet: (trackId, team) => void trackTeams.setTeam(String(trackId), team),
                      onReset: (trackId) => void trackTeams.resetTeam(String(trackId)),
                    }
                  : null
              }
              correction={{
                editing: editingTracks,
                onEditing: (on) => {
                  setEditingTracks(on);
                  if (!on) setPicked(null);
                },
                picked: pickedHere,
                onClear: () => setPicked(null),
                busy: playerTracks.correcting,
                error: playerTracks.correctionError,
                count: playerTracks.status?.record?.corrections?.length ?? 0,
                onApply: (action, trackId, scope) => {
                  if (pickedHere === null) return;
                  void playerTracks
                    .correct({
                      frame_index: pickedHere.frameIndex,
                      detection_id: pickedHere.detectionId,
                      action,
                      track_id: trackId,
                      scope,
                    })
                    .then((saved) => {
                      if (saved) setPicked(null);
                    });
                },
                onUndoLast: () => void playerTracks.undoLast(),
                onUndoAll: () => void playerTracks.undoAll(),
              }}
              ground={{
                result: trackGround.record?.result ?? null,
                reason: trackGround.reason,
                busy: trackGround.busy,
                error: trackGround.error,
                show: showGround,
                onShow: setShowGround,
                here: frameGround ?? null,
              }}
            />
          ) : null}
          {incident !== null ? (
            <BallTrackPanel
              status={ballTrack.status}
              error={ballTrack.error}
              canTrack={loaded !== null}
              onTrack={() => {
                if (loaded !== null) void ballTrack.start({ video_id: loaded.video.id });
              }}
              show={showBall}
              onShow={setShowBall}
              showCandidates={showBallCandidates}
              onShowCandidates={setShowBallCandidates}
              frameIndex={ballFrameIndex}
              point={ballPoint}
              candidates={ballCandidates?.length ?? null}
            />
          ) : null}
          {incident !== null ? (
            <IncidentDetails incident={incident} verification={verification} />
          ) : null}
        </aside>
      </div>
    </section>
  );
}
