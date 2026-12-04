import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { CandidateReview } from '../passes/CandidateReview';
import { PassScanPanel } from '../passes/PassScanPanel';
import { recommendedFrame, touchWindow, type TouchRecord } from '../passes/pass-scan-api';
import { TouchOverlay } from '../passes/TouchOverlay';
import { TouchStrip } from '../passes/TouchStrip';
import { usePassScans } from '../passes/use-pass-scans';
import { AnalysisFramePanel } from './AnalysisFramePanel';
import { AnnotationEditor } from './AnnotationEditor';
import { ContactStrip } from './ContactStrip';
import { FrameViewport } from './FrameViewport';
import { ManualFramePanel } from './ManualFramePanel';
import { PlaybackControls } from './PlaybackControls';
import { SelectionModeSwitch } from './SelectionModeSwitch';
import { VideoInfo } from './VideoInfo';
import {
  EMPTY_DRAFT,
  MAX_POINTS,
  draftFrom,
  draftToInput,
  newPointKey,
  roundPixel,
  type AnnotationDraft,
} from './annotations';
import { playbackMaxWidth } from './frame-buffer';
import { createIncident, updateAnnotations, type IncidentRecord } from './incidents-api';
import { isTyping } from './keys';
import type { ConfirmedFrame, SelectionMode, Suggestion } from './selection-method';
import { clampPosition, formatClock, frameChoice, sameFrame, type FrameChoice } from './timeline';
import { useFrameBuffer } from './use-frame-buffer';
import { usePlaybackClock } from './use-playback-clock';
import { useVideoLoader } from './use-video-loader';
import './video.css';

/** Frames loaded ahead before the playback clock starts (~240 ms at 25 fps). */
const START_BUFFER = 6;
/** Most thumbnails shown either side of a suggested touch's recommended frame. */
const MAX_STRIP_RADIUS = 5;

const sameSuggestion = (a: Suggestion | null, b: Suggestion | null) =>
  a === null || b === null ? a === b : a.scanId === b.scanId && a.touch.id === b.touch.id;

/**
 * Load a video and choose the analysis frame of an incident, in one of two
 * ways: manual selection (pause on the exact frame and confirm it), or
 * automatic detection (scan for passes, choose one, confirm its recommended
 * contact frame or a frame beside it). Either way the confirmed frame is
 * annotated and saved alike, and the incident records which way it was
 * chosen. Frames are decoded by the backend and identified by PTS, so the
 * frame shown when paused is exactly the frame that gets confirmed.
 */
export function FrameSelector({ active = true }: { readonly active?: boolean }) {
  const { video, timeline, loading, error, load } = useVideoLoader();
  const [path, setPath] = useState('');
  const [mode, setMode] = useState<SelectionMode>('manual');
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  // Manual selection: the frame picked, before it is confirmed.
  const [selected, setSelected] = useState<FrameChoice | null>(null);
  const [contactMode, setContactMode] = useState(false);
  const [contactRadius, setContactRadius] = useState(3);
  // Automatic detection: the suggested touch being reviewed.
  const [candidate, setCandidate] = useState<Suggestion | null>(null);
  const [confirmed, setConfirmed] = useState<ConfirmedFrame | null>(null);
  const [draft, setDraft] = useState<AnnotationDraft>(EMPTY_DRAFT);
  const [placing, setPlacing] = useState(false);
  const [saved, setSaved] = useState<IncidentRecord | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const details = video?.status === 'ready' ? video.details : null;
  const loaded =
    video !== null && timeline !== null && details !== null ? { video, timeline, details } : null;
  const isLoaded = loaded !== null;
  const count = timeline?.pts.length ?? 0;
  const automatic = mode === 'automatic';
  const scans = usePassScans(details !== null ? (video?.id ?? null) : null, active && automatic);

  const { shown, error: imageError, bufferedAhead } = useFrameBuffer({
    videoId: video?.id ?? null,
    timeline,
    position,
    playing,
    playbackMaxWidth: details !== null ? playbackMaxWidth(details.width) : undefined,
  });
  const shownHere = shown !== null && video !== null && shown.videoId === video.id ? shown : null;
  const shownPosition = shownHere?.position ?? null;
  // A frame can only be selected once its full-quality image is on screen.
  const frameReady = !playing && shownHere?.mode === 'paused' && shownPosition === position;
  // During playback frames can be dropped; report the one really shown.
  const displayPosition = playing && shownPosition !== null ? shownPosition : position;

  // Hold the clock at the start of playback until a few frames are loaded,
  // so playback begins with frames in hand. Fewer are needed near the end.
  const [primed, setPrimed] = useState(false);
  const needed = Math.min(START_BUFFER, Math.max(count - position, 1));
  if (!playing && primed) setPrimed(false);
  if (playing && !primed && bufferedAhead >= needed) setPrimed(true);
  const clockRunning = playing && primed;

  const onEnd = useCallback(() => setPlaying(false), []);
  usePlaybackClock(clockRunning, speed, timeline?.times ?? null, position, setPosition, onEnd);

  // Pause when the tab is hidden. Adjusting state during render when a prop
  // changes avoids an extra render pass from an effect.
  const [wasActive, setWasActive] = useState(active);
  if (active !== wasActive) {
    setWasActive(active);
    if (!active) setPlaying(false);
  }

  const goTo = useCallback(
    (p: number) => {
      setPlaying(false);
      setPosition(clampPosition(p, count));
    },
    [count],
  );

  const step = useCallback(
    (delta: number) => goTo((playing && shownPosition !== null ? shownPosition : position) + delta),
    [goTo, playing, shownPosition, position],
  );

  const togglePlay = useCallback(() => {
    if (count === 0) return;
    if (playing) {
      setPlaying(false);
      if (shownPosition !== null) setPosition(shownPosition); // stop on the frame on screen
      return;
    }
    if (position >= count - 1) setPosition(0);
    setPlaying(true);
  }, [count, playing, position, shownPosition]);

  useEffect(() => {
    if (!active || !isLoaded) return;
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === ' ' && !(event.target instanceof HTMLButtonElement)) {
        event.preventDefault();
        togglePlay();
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        step(event.key === 'ArrowLeft' ? -1 : 1);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [active, isLoaded, togglePlay, step]);

  // Forget the frame being chosen (a stored incident stays stored).
  const startOver = () => {
    setSelected(null);
    setContactMode(false);
    setCandidate(null);
    setConfirmed(null);
    setDraft(EMPTY_DRAFT);
    setPlacing(false);
    setSaved(null);
    setSaveError(null);
  };

  const handleLoad = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = path.trim();
    if (!trimmed) return;
    setPlaying(false);
    setPosition(0);
    startOver();
    void load(trimmed);
  };

  const switchMode = (next: SelectionMode) => {
    startOver();
    setMode(next);
  };

  // Annotations belong to one frame chosen one way, so confirming a
  // different frame, or the same one from another suggestion, starts a
  // new, unsaved incident.
  const confirmFrame = (choice: FrameChoice, from: Suggestion | null) => {
    if (confirmed === null || !sameFrame(choice, confirmed.choice) || !sameSuggestion(from, confirmed.from)) {
      setDraft(EMPTY_DRAFT);
      setPlacing(false);
      setSaved(null);
      setSaveError(null);
    }
    setConfirmed({ choice, from });
  };

  // Manual selection.
  const selectFrame = () => {
    if (loaded !== null && frameReady) {
      setSelected(frameChoice(loaded.timeline, loaded.video, position));
    }
  };
  const confirmSelected = () => {
    if (selected !== null) confirmFrame(selected, null);
  };

  // Automatic detection: a suggested touch opens at its recommended frame.
  const chooseTouch = (touch: TouchRecord) => {
    if (scans.selectedId === null) return;
    goTo(recommendedFrame(touch));
    setCandidate({ scanId: scans.selectedId, touch });
  };
  const confirmCandidateFrame = (frame: number) => {
    if (loaded === null || candidate === null) return;
    goTo(frame);
    confirmFrame(frameChoice(loaded.timeline, loaded.video, frame), candidate);
  };

  const addPoint = (point: { x: number; y: number }) =>
    setDraft((d) =>
      d.points.length >= MAX_POINTS
        ? d
        : {
            ...d,
            points: [
              ...d.points,
              { key: newPointKey(), label: '', x: roundPixel(point.x), y: roundPixel(point.y) },
            ],
          },
    );

  // Only the video ID and PTS are sent (and the suggestion the frame came
  // from); the backend derives every timing value.
  const save = async () => {
    if (confirmed === null) return;
    setSaving(true);
    setSaveError(null);
    try {
      const input = draftToInput(draft);
      const { choice, from } = confirmed;
      const record =
        saved === null
          ? await createIncident(
              choice.videoId,
              choice.pts,
              input,
              from !== null ? { scan_id: from.scanId, touch_id: from.touch.id } : null,
            )
          : await updateAnnotations(saved.id, input);
      setSaved(record);
      setDraft(draftFrom(record.annotations));
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const confirmedHere =
    confirmed !== null && video !== null && confirmed.choice.videoId === video.id ? confirmed : null;
  const atConfirmed = confirmedHere !== null && frameReady && position === confirmedHere.choice.position;
  const showMarkers = !playing && confirmedHere !== null && shownHere?.position === confirmedHere.choice.position;
  const savedInput =
    saved === null ? null : JSON.stringify(draftToInput(draftFrom(saved.annotations)));
  const dirty = savedInput === null || JSON.stringify(draftToInput(draft)) !== savedInput;
  const saveLabel = saving
    ? 'Saving…'
    : saved === null
      ? 'Save incident'
      : dirty
        ? 'Save annotations'
        : 'Saved';
  let saveMessage: string | null = null;
  if (saved !== null) {
    const t = saved.timing;
    saveMessage = dirty
      ? 'You have unsaved annotation changes.'
      : `Stored as ${saved.id}: frame index ${t.frame_index}, PTS ${t.pts}, ${t.time_exact} s. ` +
        'Open it in Frame sequence.';
  }

  // Automatic detection: the suggested touch's window, and the frame it was confirmed at.
  const touchFrames = candidate !== null ? touchWindow(candidate.touch) : null;
  const inWindow = touchFrames !== null && displayPosition >= touchFrames.first && displayPosition <= touchFrames.last;
  const recommended = candidate !== null ? recommendedFrame(candidate.touch) : null;
  const confirmedFromCandidate =
    confirmedHere !== null && candidate !== null && sameSuggestion(confirmedHere.from, candidate)
      ? confirmedHere.choice.position
      : null;

  let contactStrip: { centre: number; radius: number; probabilities?: ReadonlyMap<number, number> } | null = null;
  if (automatic && candidate !== null && touchFrames !== null && recommended !== null) {
    const r = candidate.touch.refinement;
    contactStrip = {
      centre: recommended,
      radius: Math.min(Math.max(recommended - touchFrames.first, touchFrames.last - recommended, 1), MAX_STRIP_RADIUS),
      probabilities: r ? new Map(r.frames.map((f) => [f.frame_index, f.probability])) : undefined,
    };
  } else if (!automatic && contactMode && selected !== null) {
    contactStrip = { centre: selected.position, radius: contactRadius };
  }

  const emptyHint = automatic
    ? candidate === null
      ? 'Scan for passes and choose a touch; its recommended contact frame opens for you to confirm.'
      : 'Confirm the recommended contact frame, or a frame beside it.'
    : 'Select the contact frame and confirm it.';

  return (
    <section className="frame-tool" aria-label="Frame selection">
      <header className="frame-tool__header">
        <h1>Frame selection</h1>
        <form className="frame-tool__load" onSubmit={handleLoad}>
          <label htmlFor="video-path">Video file path</label>
          <input
            id="video-path"
            type="text"
            value={path}
            spellCheck={false}
            autoComplete="off"
            placeholder="C:\…\offside-reconstruction\data\samples\clip.mkv"
            onChange={(event) => setPath(event.target.value)}
          />
          <button type="submit" disabled={loading || path.trim() === ''}>
            Load video
          </button>
        </form>
        <p className="frame-tool__hint">
          The file must be inside the repository&apos;s data folder, or a folder listed in
          OFFSIDE_MEDIA_ROOTS.
        </p>
        {loading && video?.status === 'probing' ? (
          <p role="status">
            Measuring the timestamp of every frame in {video.file_name}. A full match half can
            take a few minutes.
          </p>
        ) : null}
        {error ? (
          <p className="frame-tool__error" role="alert">
            {error}
          </p>
        ) : null}
      </header>

      {loaded !== null ? (
        <>
          <SelectionModeSwitch mode={mode} onChange={switchMode} unsaved={confirmedHere !== null && dirty} />
          <div className="frame-tool__body">
            <div className="frame-tool__main">
              <FrameViewport
                key={loaded.video.id}
                src={shownHere?.url ?? null}
                width={loaded.details.width}
                height={loaded.details.height}
                alt={`Frame ${displayPosition + 1} of ${loaded.video.file_name}`}
                markers={
                  showMarkers
                    ? draft.points.map((p) => ({ id: p.key, label: p.label, x: p.x, y: p.y }))
                    : undefined
                }
                onPick={placing && atConfirmed ? addPoint : undefined}
                overlay={
                  automatic && candidate !== null && !playing && inWindow ? (
                    <TouchOverlay
                      width={loaded.details.width}
                      height={loaded.details.height}
                      touch={candidate.touch}
                      frame={displayPosition}
                    />
                  ) : undefined
                }
              />
              <p className="frame-tool__status" aria-live={playing ? 'off' : 'polite'}>
                {`Frame ${displayPosition + 1} of ${count} · ${formatClock(loaded.timeline.times[displayPosition])} · PTS ${loaded.timeline.pts[displayPosition]}`}
                {frameReady || playing ? '' : ' · loading…'}
              </p>
              {imageError ? <p className="frame-tool__error">{imageError}</p> : null}
              <PlaybackControls
                playing={playing}
                position={displayPosition}
                count={count}
                times={loaded.timeline.times}
                speed={speed}
                onTogglePlay={togglePlay}
                onStep={step}
                onSeek={goTo}
                onSpeedChange={setSpeed}
              />
              {automatic && scans.status !== null ? (
                <TouchStrip
                  count={count}
                  first={scans.status.scan.first_frame_index}
                  last={scans.status.scan.last_frame_index}
                  touches={scans.status.touches}
                  current={displayPosition}
                  chosenId={candidate?.touch.id ?? null}
                  onPick={chooseTouch}
                />
              ) : null}
              <p className="frame-tool__hint">
                Space plays and pauses · ← → step one frame · scroll to zoom · drag to pan ·
                double-click resets zoom
              </p>
              {automatic && candidate === null ? (
                <p className="frame-tool__hint">
                  {scans.status === null
                    ? 'Scan the video, or a stretch of it, for passes in the panel beside the frame.'
                    : 'Choose a touch from the list or the strip under the timeline.'}
                </p>
              ) : null}
              {automatic && candidate !== null ? (
                <CandidateReview
                  touch={candidate.touch}
                  timeline={loaded.timeline}
                  current={displayPosition}
                  confirmed={confirmedFromCandidate}
                  onShow={goTo}
                  onUse={confirmCandidateFrame}
                />
              ) : null}
              {contactStrip !== null ? (
                <ContactStrip
                  videoId={loaded.video.id}
                  timeline={loaded.timeline}
                  centre={contactStrip.centre}
                  current={position}
                  radius={contactStrip.radius}
                  onPick={goTo}
                  probabilities={contactStrip.probabilities}
                />
              ) : null}
            </div>
            <aside className="frame-tool__side">
              {automatic ? (
                <PassScanPanel
                  scans={scans}
                  timeline={loaded.timeline}
                  position={displayPosition}
                  chosenId={candidate?.touch.id ?? null}
                  onChoose={chooseTouch}
                />
              ) : (
                <ManualFramePanel
                  canSelect={frameReady}
                  selected={selected}
                  confirmed={confirmedHere?.choice ?? null}
                  contactMode={contactMode}
                  contactRadius={contactRadius}
                  onSelect={selectFrame}
                  onConfirm={confirmSelected}
                  onJumpToSelected={() => {
                    if (selected !== null) goTo(selected.position);
                  }}
                  onContactModeChange={setContactMode}
                  onContactRadiusChange={setContactRadius}
                />
              )}
              <AnalysisFramePanel
                confirmed={confirmedHere}
                emptyHint={emptyHint}
                onJumpToConfirmed={() => {
                  if (confirmedHere !== null) goTo(confirmedHere.choice.position);
                }}
                annotationEditor={
                  <AnnotationEditor
                    draft={draft}
                    onChange={setDraft}
                    placing={placing}
                    onPlacingChange={setPlacing}
                    canPlace={atConfirmed}
                  />
                }
                canSave={confirmedHere !== null && dirty && !saving}
                saveLabel={saveLabel}
                saveMessage={saveMessage}
                saveError={saveError}
                onSave={() => void save()}
              />
              <VideoInfo fileName={loaded.video.file_name} details={loaded.details} />
            </aside>
          </div>
        </>
      ) : null}
    </section>
  );
}
