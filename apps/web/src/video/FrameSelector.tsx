import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { PassScanPanel } from '../passes/PassScanPanel';
import type { TouchRecord } from '../passes/pass-scan-api';
import { TouchOverlay } from '../passes/TouchOverlay';
import { TouchStrip } from '../passes/TouchStrip';
import { usePassScans } from '../passes/use-pass-scans';
import { AnalysisFramePanel } from './AnalysisFramePanel';
import { AnnotationEditor } from './AnnotationEditor';
import { ContactStrip } from './ContactStrip';
import { FrameViewport } from './FrameViewport';
import { PlaybackControls } from './PlaybackControls';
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
import { clampPosition, formatClock, frameChoice, sameFrame, type FrameChoice } from './timeline';
import { useFrameBuffer } from './use-frame-buffer';
import { usePlaybackClock } from './use-playback-clock';
import { useVideoLoader } from './use-video-loader';
import './video.css';

/** Frames loaded ahead before the playback clock starts (~240 ms at 25 fps). */
const START_BUFFER = 6;
/** A frame confirmed this close to a suggested touch is recorded as chosen from it. */
const CANDIDATE_RANGE = 25;
/** The suggested touch is drawn this many frames either side of it. */
const OVERLAY_RANGE = 3;

/**
 * Load a video, find the moment of the pass, and confirm it as the analysis
 * frame. Frames are decoded by the backend and identified by PTS, so the
 * frame shown when paused is exactly the frame that gets selected.
 */
export function FrameSelector({ active = true }: { readonly active?: boolean }) {
  const { video, timeline, loading, error, load } = useVideoLoader();
  const [path, setPath] = useState('');
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [selected, setSelected] = useState<FrameChoice | null>(null);
  const [confirmed, setConfirmed] = useState<FrameChoice | null>(null);
  const [contactMode, setContactMode] = useState(false);
  const [contactRadius, setContactRadius] = useState(3);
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
  const scans = usePassScans(details !== null ? (video?.id ?? null) : null, active);
  const [candidate, setCandidate] = useState<{ scanId: string; touch: TouchRecord } | null>(null);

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

  const handleLoad = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = path.trim();
    if (!trimmed) return;
    setPlaying(false);
    setPosition(0);
    setSelected(null);
    setConfirmed(null);
    setContactMode(false);
    setDraft(EMPTY_DRAFT);
    setPlacing(false);
    setSaved(null);
    setSaveError(null);
    setCandidate(null);
    void load(trimmed);
  };

  // A suggested touch: go to its frame, select it and show its neighbours.
  const chooseTouch = (touch: TouchRecord) => {
    if (loaded === null || scans.selectedId === null) return;
    goTo(touch.frame_index);
    setSelected(frameChoice(loaded.timeline, loaded.video, touch.frame_index));
    setContactMode(true);
    setCandidate({ scanId: scans.selectedId, touch });
  };

  const selectFrame = () => {
    if (loaded !== null && frameReady) {
      setSelected(frameChoice(loaded.timeline, loaded.video, position));
    }
  };

  // Annotations belong to one frame, so confirming a different frame starts
  // a new, unsaved incident.
  const confirmSelected = () => {
    if (selected === null) return;
    if (!sameFrame(selected, confirmed)) {
      setDraft(EMPTY_DRAFT);
      setPlacing(false);
      setSaved(null);
      setSaveError(null);
    }
    setConfirmed(selected);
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

  // Only the video ID and PTS are sent; the backend derives every timing value.
  const save = async () => {
    if (confirmed === null) return;
    setSaving(true);
    setSaveError(null);
    try {
      const input = draftToInput(draft);
      const fromTouch =
        candidate !== null && Math.abs(confirmed.position - candidate.touch.frame_index) <= CANDIDATE_RANGE
          ? { scan_id: candidate.scanId, touch_id: candidate.touch.id }
          : null;
      const record =
        saved === null
          ? await createIncident(confirmed.videoId, confirmed.pts, input, fromTouch)
          : await updateAnnotations(saved.id, input);
      setSaved(record);
      setDraft(draftFrom(record.annotations));
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const atConfirmed =
    confirmed !== null &&
    video !== null &&
    confirmed.videoId === video.id &&
    frameReady &&
    position === confirmed.position;
  const showMarkers =
    !playing &&
    confirmed !== null &&
    video !== null &&
    confirmed.videoId === video.id &&
    shownHere?.position === confirmed.position;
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
                candidate !== null && !playing && Math.abs(displayPosition - candidate.touch.frame_index) <= OVERLAY_RANGE ? (
                  <TouchOverlay
                    width={loaded.details.width}
                    height={loaded.details.height}
                    touch={candidate.touch}
                    offset={displayPosition - candidate.touch.frame_index}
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
            {scans.status !== null ? (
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
            {candidate !== null ? (
              <p className="frame-tool__hint">
                {`Suggested touch at frame ${candidate.touch.frame_index + 1} (${Math.round(candidate.touch.confidence * 100)}% likely). ` +
                  'Step through its frames, select the contact frame and confirm it; the incident records that it came from this suggestion.'}
              </p>
            ) : null}
            <p className="frame-tool__hint">
              Space plays and pauses · ← → step one frame · scroll to zoom · drag to pan ·
              double-click resets zoom
            </p>
            {contactMode && selected !== null ? (
              <ContactStrip
                videoId={loaded.video.id}
                timeline={loaded.timeline}
                centre={selected.position}
                current={position}
                radius={contactRadius}
                onPick={goTo}
              />
            ) : null}
          </div>
          <aside className="frame-tool__side">
            <AnalysisFramePanel
              annotationEditor={
                <AnnotationEditor
                  draft={draft}
                  onChange={setDraft}
                  placing={placing}
                  onPlacingChange={setPlacing}
                  canPlace={atConfirmed}
                />
              }
              canSave={confirmed !== null && dirty && !saving}
              saveLabel={saveLabel}
              saveMessage={saveMessage}
              saveError={saveError}
              onSave={() => void save()}
              canSelect={frameReady}
              selected={selected}
              confirmed={confirmed}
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
            <PassScanPanel
              scans={scans}
              timeline={loaded.timeline}
              position={displayPosition}
              chosenId={candidate?.touch.id ?? null}
              onChoose={chooseTouch}
            />
            <VideoInfo fileName={loaded.video.file_name} details={loaded.details} />
          </aside>
        </div>
      ) : null}
    </section>
  );
}
