"""ByteTrack and BoT-SORT: which detection in each frame is which person.

Both trackers follow the same steps for every frame:

1. **Predict** where every existing track will be (its Kalman filter,
   ``kalman``); BoT-SORT then moves each prediction by the camera's motion
   between the two frames (``gmc``).
2. **Compare** the frame's confident detections (score at least
   ``high_threshold``) with the predictions of every track, both those
   seen in the last frame and those lost for a while: the cost is one minus
   their IoU, times the detection's score (``matching.fuse_score``). With
   ``appearance``, a pair that overlaps enough (cost at most
   ``proximity_cost``) and whose kits look alike (distance at most
   ``appearance_cost``) may instead cost its kit distance, whichever is
   lower.
3. **Associate** by the minimum-cost assignment, no pair costing more than
   ``match_cost`` (``matching.assign``).
4. The tracks seen in the last frame and still unmatched are compared with
   the **unsure detections** (``low_threshold`` to ``high_threshold``) by
   IoU alone: an occluded or blurred player scores low, but where a track
   predicts someone, a low score is still that player (ByteTrack's idea).
5. A track that has just started, and was seen in one frame only, must
   match one of the remaining confident detections now (cost at most
   ``unconfirmed_match_cost``) or it is dropped as a false start.
6. Each remaining detection scoring at least ``new_track_threshold``
   starts a **new track**, with a new ID.
7. **Update** each matched track's filter with its detection (and, with
   ``appearance``, its smoothed kit). A track unmatched in this frame is
   **lost**; a lost track that matches again later keeps its ID.
8. **Retire** a track lost for longer than ``lost_s`` seconds: the
   player has left the picture or cannot be told from the others any more.
   Of two tracks on the same person (IoU at least ``duplicate_iou``), the
   younger is dropped.

BoT-SORT differs from ByteTrack in three ways: its Kalman state holds the
box's width rather than its aspect ratio (``kalman``), it compensates the
camera's motion, and it can use appearance. The published BoT-SORT uses a
re-identification network's embedding; here the appearance is the kit
colour descriptor of ``detection.kit``, which tells teams and officials
apart but not two players of one team. ``kit_gate`` goes further than
either published tracker: a pair whose kits differ by more than the gate
cannot be matched at all, so a track cannot jump from a player to an
opponent marking them (see docs/experiments/player-tracking.md). Both
trackers use their published
thresholds in ``BYTETRACK`` and ``BOTSORT``, and the settings tuned on
SoccerNet GSR in ``BYTETRACK_TUNED`` and ``BOTSORT_TUNED`` (what the app
uses); the detector here keeps nothing below 0.15, which is then the real
low threshold.

The tracker is fed one frame at a time (``update``). For each frame it
returns the online answer, which tracks were seen in that frame and with
which detection; ``finish`` returns every confirmed track's whole
history, including the first detection of each track (which the online
answer cannot give, as a track is confirmed only in its second frame).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal

import numpy as np

from .kalman import XyahKalman, XywhKalman, warp
from .appearance import cosine_distance
from .matching import appearance_cost, assign, fuse_score, iou, iou_cost

TRACKED, LOST, REMOVED = "tracked", "lost", "removed"


@dataclass(frozen=True)
class TrackerSettings:
    name: Literal["bytetrack", "botsort"]
    #: Detections at least this confident take part in the first association.
    high_threshold: float
    #: Unsure detections above this take part in the second association.
    low_threshold: float
    #: An unmatched detection at least this confident starts a new track.
    new_track_threshold: float
    match_cost: float = 0.8
    second_match_cost: float = 0.5
    unconfirmed_match_cost: float = 0.7
    #: Multiply the IoU similarity by the detection's score (first and
    #: unconfirmed associations).
    fuse_score: bool = True
    #: A track lost this long is retired (ByteTrack's 30-frame buffer at
    #: 30 fps).
    lost_s: float = 1.0
    kalman: Literal["xyah", "xywh"] = "xyah"
    camera_motion: bool = False
    appearance: bool = False
    proximity_cost: float = 0.5
    appearance_cost: float = 0.25
    #: Weight of a track's old kit when a new one is averaged in.
    feature_momentum: float = 0.9
    #: A track may not take a detection whose kit is farther than this
    #: from the track's (when both are known), in any association; ``None``
    #: for no gate. Not part of either published tracker (see below).
    kit_gate: float | None = None
    #: Two tracks overlapping this much are one person.
    duplicate_iou: float = 0.85
    #: How features are compared: ``kit`` (``detection.kit`` descriptors,
    #: Hellinger) or ``cosine`` (``appearance`` embeddings).
    feature_metric: Literal["kit", "cosine"] = "kit"
    #: A track's feature is updated only from a detection overlapping no
    #: other detection by this much or more (a box covering two people
    #: mixes their looks); ``None``: from every detection.
    isolated_iou: float | None = None
    #: Keep this many of a track's past features and compare with the
    #: nearest; 0: one running average (``feature_momentum``).
    gallery: int = 0
    #: Appearance may match a lost track to a detection farther than
    #: ``proximity_cost`` allows, up to this IoU cost (1: anywhere).
    lost_proximity_cost: float | None = None
    #: Each frame a track is lost its velocity is multiplied by this.
    lost_velocity_decay: float = 1.0
    #: A lost track's box grows by this fraction of its size per frame
    #: lost (up to ``lost_buffer_max``) when compared with detections.
    lost_buffer: float = 0.0
    lost_buffer_max: float = 1.0
    #: Observation-centric re-update (OC-SORT): when a lost track is found
    #: again, its filter is re-run along a straight line from its last
    #: detection, so its velocity is not the drift of the frames unseen.
    reupdate: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


#: ByteTrack's published settings (MOT17).
BYTETRACK = TrackerSettings("bytetrack", high_threshold=0.5, low_threshold=0.1, new_track_threshold=0.6)
#: BoT-SORT's published settings (MOT17), without re-identification.
BOTSORT = TrackerSettings("botsort", high_threshold=0.6, low_threshold=0.1, new_track_threshold=0.7,
                          kalman="xywh", camera_motion=True)
#: Each tracker tuned on SoccerNet GSR (the ``valid`` clips the detector
#: was not trained on; docs/experiments/player-tracking.md), for this
#: project's detector: both accept looser first matches (``match_cost``
#: 0.9) and stricter matches of unsure detections (0.4); ByteTrack takes
#: confident detections from 0.3 and retires lost tracks sooner, BoT-SORT
#: from 0.5 and keeps them for 2 s.
BYTETRACK_TUNED = replace(BYTETRACK, high_threshold=0.3, new_track_threshold=0.5, match_cost=0.9,
                          second_match_cost=0.4, lost_s=0.5)
BOTSORT_TUNED = replace(BOTSORT, high_threshold=0.5, new_track_threshold=0.6, match_cost=0.9,
                        second_match_cost=0.4, lost_s=2.0)
#: The settings the app uses for each tracker.
TRACKERS = {"bytetrack": BYTETRACK_TUNED, "botsort": BOTSORT_TUNED}


def settings_for(name: str, **changes) -> TrackerSettings:
    if name not in TRACKERS:
        raise ValueError(f"Unknown tracker {name!r}; expected one of {sorted(TRACKERS)}.")
    return replace(TRACKERS[name], **changes)


class Track:
    """One person's track: its filter state and the detections it took."""

    def __init__(self, track_id: int, mean: np.ndarray, covariance: np.ndarray, score: float, frame: int,
                 feature: np.ndarray | None) -> None:
        self.id = track_id
        self.mean, self.covariance = mean, covariance
        self.score = score
        self.state = TRACKED
        self.confirmed = False
        self.start_frame = self.end_frame = frame
        self.feature = feature
        self.gallery: list[np.ndarray] = [] if feature is None else [feature]
        #: The filter state just after the last detection, moved by the
        #: camera since (for ``reupdate``).
        self.saved: tuple[np.ndarray, np.ndarray] = (mean.copy(), covariance.copy())
        #: ``(frame, detection index)`` of every detection this track took.
        self.history: list[tuple[int, int]] = []


class Tracker:
    """ByteTrack or BoT-SORT, by ``settings``. ``fps`` converts ``lost_s``
    to frames."""

    def __init__(self, settings: TrackerSettings = BYTETRACK, fps: float = 25.0) -> None:
        self.settings = settings
        self.fps = fps
        self.kalman = XywhKalman() if settings.kalman == "xywh" else XyahKalman()
        self.max_lost = max(1, int(round(settings.lost_s * fps)))
        self.frame = 0
        self._next_id = 1
        self._tracked: list[Track] = []
        self._lost: list[Track] = []
        self._all: list[Track] = []
        self._frame_boxes: np.ndarray | None = None

    def reset(self) -> None:
        """End every track (e.g. at a cut to another camera). IDs keep
        counting, so a person seen after the cut gets a new one."""
        for t in self._tracked + self._lost:
            t.state = REMOVED
        self._tracked, self._lost = [], []

    def update(self, boxes: np.ndarray, scores: np.ndarray, features: np.ndarray | None = None,
               feature_valid: np.ndarray | None = None, motion: np.ndarray | None = None
               ) -> list[tuple[int, int]]:
        """Take one frame's person detections: ``(N, 4)`` boxes (source
        pixels), ``(N,)`` scores, optionally ``(N, D)`` kit descriptors and
        which are valid, and the camera's motion from the previous frame
        (2x3, used only with ``camera_motion``). Returns the ``(track id,
        detection index)`` of every confirmed track seen in this frame."""
        s = self.settings
        self.frame += 1
        frame = self.frame
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        scores = np.asarray(scores, np.float64).reshape(-1)
        self._frame_boxes = boxes
        use_features = (s.appearance or s.kit_gate is not None) and features is not None
        if use_features:
            features = np.asarray(features, np.float64)
            feature_valid = (np.ones(len(boxes), bool) if feature_valid is None
                             else np.asarray(feature_valid, bool))
        high = np.flatnonzero(scores >= s.high_threshold)
        low = np.flatnonzero((scores > s.low_threshold) & (scores < s.high_threshold))

        unconfirmed = [t for t in self._tracked if not t.confirmed]
        pool = [t for t in self._tracked if t.confirmed] + self._lost
        self._predict(pool)
        if s.camera_motion and motion is not None:
            self._warp(pool + unconfirmed, np.asarray(motion, np.float64))

        activated: list[Track] = []
        lost_now: list[Track] = []
        removed_now: list[Track] = []

        # First association: confident detections, every track.
        cost = self._cost(pool, boxes[high], scores[high], features, feature_valid, high, use_features)
        matches, free_tracks, free_high = assign(cost, s.match_cost)
        for r, c in matches:
            self._take(pool[r], boxes[high[c]], scores[high[c]], high[c], features, feature_valid, use_features)
            activated.append(pool[r])
        # Second association: unsure detections, tracks seen in the last frame.
        remaining = [pool[r] for r in free_tracks if pool[r].state == TRACKED]
        cost = self._gate(iou_cost(self._boxes(remaining), boxes[low]), remaining, features, feature_valid, low,
                          use_features)
        matches, still_free, _ = assign(cost, s.second_match_cost)
        for r, c in matches:
            self._take(remaining[r], boxes[low[c]], scores[low[c]], low[c], features, feature_valid, use_features)
            activated.append(remaining[r])
        for r in still_free:
            remaining[r].state = LOST
            lost_now.append(remaining[r])
        # Tracks started in the last frame must be confirmed now.
        left = high[free_high]
        cost = self._cost(unconfirmed, boxes[left], scores[left], features, feature_valid, left, use_features)
        matches, unmatched, free_left = assign(cost, s.unconfirmed_match_cost)
        for r, c in matches:
            self._take(unconfirmed[r], boxes[left[c]], scores[left[c]], left[c], features, feature_valid,
                       use_features)
            activated.append(unconfirmed[r])
        for r in unmatched:
            unconfirmed[r].state = REMOVED
            removed_now.append(unconfirmed[r])
        # New tracks.
        for c in free_left:
            k = left[c]
            if scores[k] < s.new_track_threshold:
                continue
            activated.append(self._start(boxes[k], scores[k], k, features, feature_valid, use_features))
        # Retire tracks lost too long.
        for t in self._lost:
            if t.state == LOST and frame - t.end_frame > self.max_lost:
                t.state = REMOVED
                removed_now.append(t)

        ids = {id(t) for t in activated}
        tracked = [t for t in self._tracked if t.state == TRACKED and id(t) not in ids] + activated
        tracked = [t for t in tracked if t.state == TRACKED]
        lost = [t for t in self._lost + lost_now if t.state == LOST]
        self._tracked, self._lost = self._without_duplicates(tracked, lost)
        return [(t.id, t.history[-1][1]) for t in self._tracked if t.confirmed and t.end_frame == frame]

    def finish(self) -> list[Track]:
        """Every confirmed track, in order of ID, with its whole history."""
        return sorted((t for t in self._all if t.confirmed), key=lambda t: t.id)

    # Steps.
    def _predict(self, tracks: list[Track]) -> None:
        if not tracks:
            return
        means = np.stack([t.mean for t in tracks]).copy()
        for i, t in enumerate(tracks):
            if t.state != TRACKED:
                # A lost track's size is held still (as in ByteTrack and BoT-SORT).
                if self.settings.kalman == "xywh":
                    means[i, 6:8] = 0
                else:
                    means[i, 7] = 0
                means[i, 4:6] *= self.settings.lost_velocity_decay
        means, covariances = self.kalman.predict(means, np.stack([t.covariance for t in tracks]))
        for i, t in enumerate(tracks):
            t.mean, t.covariance = means[i], covariances[i]

    def _warp(self, tracks: list[Track], affine: np.ndarray) -> None:
        if not tracks:
            return
        if self.settings.kalman != "xywh":
            # Only the centre can be moved for an aspect-ratio state.
            for t in tracks:
                t.mean[:2] = affine[:, :2] @ t.mean[:2] + affine[:, 2]
                t.saved[0][:2] = affine[:, :2] @ t.saved[0][:2] + affine[:, 2]
            return
        means, covariances = warp(np.stack([t.mean for t in tracks]), np.stack([t.covariance for t in tracks]),
                                  affine)
        saved_means, saved_covariances = warp(np.stack([t.saved[0] for t in tracks]),
                                              np.stack([t.saved[1] for t in tracks]), affine)
        for i, t in enumerate(tracks):
            t.mean, t.covariance = means[i], covariances[i]
            t.saved = (saved_means[i], saved_covariances[i])

    def _boxes(self, tracks: list[Track], buffered: bool = False) -> np.ndarray:
        if not tracks:
            return np.zeros((0, 4))
        boxes = np.stack([self.kalman.box(t.mean) for t in tracks])
        s = self.settings
        if buffered and s.lost_buffer > 0:
            grow = np.array([min(s.lost_buffer * (self.frame - t.end_frame - 1), s.lost_buffer_max)
                             if t.state == LOST else 0.0 for t in tracks])
            half = (boxes[:, 2:] - boxes[:, :2]) * grow[:, None] / 2
            boxes = np.concatenate([boxes[:, :2] - half, boxes[:, 2:] + half], axis=1)
        return boxes

    def _cost(self, tracks: list[Track], boxes: np.ndarray, scores: np.ndarray, features, valid, index,
              use_features: bool) -> np.ndarray:
        s = self.settings
        cost = iou_cost(self._boxes(tracks, buffered=True), boxes)
        far = cost > s.proximity_cost
        if s.lost_proximity_cost is not None and cost.size:
            lost = np.array([t.state == LOST for t in tracks])
            far[lost] = cost[lost] > s.lost_proximity_cost
        if s.fuse_score:
            cost = fuse_score(cost, scores)
        if use_features and s.appearance and cost.size:
            looks = self._kit_distance(tracks, features, valid, index)
            looks[looks > s.appearance_cost] = 1.0
            looks[far] = 1.0
            cost = np.minimum(cost, looks)
        return self._gate(cost, tracks, features, valid, index, use_features)

    def _kit_distance(self, tracks: list[Track], features, valid, index) -> np.ndarray:
        """Feature distance of each track to each detection (0 to 1); 1
        where either is unknown. With a ``gallery``, the nearest of the
        track's kept features."""
        s = self.settings
        if s.gallery > 0:
            out = np.ones((len(tracks), len(index)))
            for r, t in enumerate(tracks):
                if t.gallery:
                    out[r] = self._distance(np.stack(t.gallery), np.ones(len(t.gallery), bool), features[index],
                                            valid[index]).min(axis=0)
            return out
        track_features = np.stack([t.feature if t.feature is not None else np.zeros(features.shape[1])
                                   for t in tracks])
        track_valid = np.array([t.feature is not None for t in tracks])
        return self._distance(track_features, track_valid, features[index], valid[index])

    def _distance(self, a, a_valid, b, b_valid) -> np.ndarray:
        if self.settings.feature_metric == "kit":
            return appearance_cost(a, a_valid, b, b_valid)
        cost = cosine_distance(a, b)
        cost[~np.asarray(a_valid, bool), :] = 1.0
        cost[:, ~np.asarray(b_valid, bool)] = 1.0
        return cost

    def _gate(self, cost: np.ndarray, tracks: list[Track], features, valid, index, use_features: bool) -> np.ndarray:
        gate = self.settings.kit_gate
        if gate is None or not use_features or not cost.size:
            return cost
        track_valid = np.array([t.feature is not None for t in tracks])
        known = track_valid[:, None] & np.asarray(valid, bool)[index][None, :]
        cost = cost.copy()
        cost[known & (self._kit_distance(tracks, features, valid, index) > gate)] = 1.0 + gate
        return cost

    def _take(self, track: Track, box: np.ndarray, score: float, index: int, features, valid,
              use_features: bool) -> None:
        """Correct a track with its detection in this frame."""
        s = self.settings
        gap = self.frame - track.end_frame
        z = self.kalman.measure(box)
        if s.reupdate and gap > 1 and track.confirmed:
            track.mean, track.covariance = self._reupdate(track, z, gap)
        else:
            track.mean, track.covariance = self.kalman.correct(track.mean, track.covariance, z)
        track.saved = (track.mean.copy(), track.covariance.copy())
        track.confirmed = True
        track.state = TRACKED
        track.score = float(score)
        track.end_frame = self.frame
        track.history.append((self.frame, int(index)))
        if use_features and valid[index] and self._isolated(index):
            feature = features[index]
            if s.feature_metric == "cosine":
                feature = feature / max(float(np.linalg.norm(feature)), 1e-12)
            if track.feature is None:
                track.feature = feature.copy()
            else:
                m = s.feature_momentum
                track.feature = m * track.feature + (1 - m) * feature
                if s.feature_metric == "cosine":
                    track.feature = track.feature / max(float(np.linalg.norm(track.feature)), 1e-12)
            if s.gallery > 0:
                track.gallery.append(feature.copy())
                del track.gallery[:-s.gallery]

    def _isolated(self, index: int) -> bool:
        if self.settings.isolated_iou is None or self._frame_boxes is None or len(self._frame_boxes) < 2:
            return True
        overlap = iou(self._frame_boxes[index:index + 1], self._frame_boxes)[0]
        overlap[index] = 0.0
        return bool(overlap.max() < self.settings.isolated_iou)

    def _reupdate(self, track: Track, z: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray]:
        """OC-SORT's re-update: from the state at the last detection (moved
        by the camera since), predict and correct along a straight line of
        virtual detections to this one, one per frame unseen."""
        mean, covariance = track.saved
        start = self.kalman.measure(self.kalman.box(mean))
        for k in range(1, gap + 1):
            m, c = self.kalman.predict(mean[None], covariance[None])
            virtual = start + (z - start) * k / gap
            mean, covariance = self.kalman.correct(m[0], c[0], virtual)
        return mean, covariance

    def _start(self, box: np.ndarray, score: float, index: int, features, valid, use_features: bool) -> Track:
        mean, covariance = self.kalman.initiate(self.kalman.measure(box))
        feature = features[index].copy() if use_features and valid[index] else None
        if feature is not None and self.settings.feature_metric == "cosine":
            feature = feature / max(float(np.linalg.norm(feature)), 1e-12)
        track = Track(self._next_id, mean, covariance, float(score), self.frame, feature)
        self._next_id += 1
        # Only in the very first frame is a track confirmed at once.
        track.confirmed = self.frame == 1
        track.history.append((self.frame, int(index)))
        self._all.append(track)
        return track

    def _without_duplicates(self, tracked: list[Track], lost: list[Track]) -> tuple[list[Track], list[Track]]:
        """Drop lost tracks that are being tracked again, then, of a tracked
        and a lost track on one person, the younger."""
        tracked_ids = {t.id for t in tracked}
        lost = [t for t in lost if t.id not in tracked_ids]
        if not tracked or not lost:
            return tracked, lost
        overlap = iou(self._boxes(tracked), self._boxes(lost))
        drop_tracked, drop_lost = set(), set()
        for i, j in zip(*np.nonzero(overlap >= self.settings.duplicate_iou)):
            a, b = tracked[i], lost[j]
            if self.frame - a.start_frame > self.frame - b.start_frame:
                drop_lost.add(j)
            else:
                drop_tracked.add(i)
        for i in drop_tracked:
            tracked[i].state = REMOVED
        for j in drop_lost:
            lost[j].state = REMOVED
        return ([t for i, t in enumerate(tracked) if i not in drop_tracked],
                [t for j, t in enumerate(lost) if j not in drop_lost])
