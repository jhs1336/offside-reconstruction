import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';
import { frameImageUrl } from './api';
import { AnalysisFramePanel } from './AnalysisFramePanel';
import { ContactStrip } from './ContactStrip';
import { FrameViewport } from './FrameViewport';
import { PlaybackControls } from './PlaybackControls';
import { VideoInfo } from './VideoInfo';
import { clampPosition, formatClock, frameChoice, type FrameChoice } from './timeline';
import { useFrameImage, type FrameRequest } from './use-frame-image';
import { usePlaybackClock } from './use-playback-clock';
import { useVideoLoader } from './use-video-loader';
import './video.css';

/** Smaller frames during playback keep it closer to real time. */
const PLAYBACK_MAX_WIDTH = 960;

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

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

  const details = video?.status === 'ready' ? video.details : null;
  const loaded =
    video !== null && timeline !== null && details !== null ? { video, timeline, details } : null;
  const isLoaded = loaded !== null;
  const count = timeline?.pts.length ?? 0;

  const request = useMemo<FrameRequest | null>(() => {
    if (video === null || timeline === null) return null;
    const pts = timeline.pts[clampPosition(position, timeline.pts.length)];
    const maxWidth = playing ? PLAYBACK_MAX_WIDTH : undefined;
    return {
      key: `${video.id}:${pts}:${maxWidth ?? 'full'}`,
      url: frameImageUrl(video.id, pts, { maxWidth, quality: playing ? 75 : 92 }),
      pts,
      videoId: video.id,
    };
  }, [video, timeline, position, playing]);

  const { shown, error: imageError } = useFrameImage(request);
  const shownHere = shown !== null && video !== null && shown.videoId === video.id ? shown : null;
  const shownPosition =
    shownHere !== null && timeline !== null ? (timeline.positionOf.get(shownHere.pts) ?? null) : null;
  // A frame can only be selected once it is actually on screen.
  const frameReady = !playing && shownPosition === position;
  // During playback frames can be dropped; report the one really shown.
  const displayPosition = playing && shownPosition !== null ? shownPosition : position;

  const onEnd = useCallback(() => setPlaying(false), []);
  usePlaybackClock(playing, speed, timeline?.times ?? null, position, setPosition, onEnd);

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
    void load(trimmed);
  };

  const selectFrame = () => {
    if (loaded !== null && frameReady) {
      setSelected(frameChoice(loaded.timeline, loaded.video, position));
    }
  };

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
              canSelect={frameReady}
              selected={selected}
              confirmed={confirmed}
              contactMode={contactMode}
              contactRadius={contactRadius}
              onSelect={selectFrame}
              onConfirm={() => setConfirmed(selected)}
              onJumpToSelected={() => {
                if (selected !== null) goTo(selected.position);
              }}
              onContactModeChange={setContactMode}
              onContactRadiusChange={setContactRadius}
            />
            <VideoInfo fileName={loaded.video.file_name} details={loaded.details} />
          </aside>
        </div>
      ) : null}
    </section>
  );
}
