"""Multi-object tracking metrics: HOTA, CLEAR MOT (MOTA) and IDF1.

Each follows the definition in TrackEval (Luiten et al.), the reference
implementation the MOTChallenge and SoccerNet tracking benchmarks use, with
box IoU as the similarity:

- **HOTA** (Higher Order Tracking Accuracy), the geometric mean of
  detection accuracy (DetA: TP / (TP + FN + FP)) and association accuracy
  (AssA: for each true positive, how much of the two identities' whole
  lives agree), averaged over IoU thresholds 0.05 to 0.95. Each frame's
  matching prefers pairs whose identities agree over the whole clip.
- **MOTA** = 1 - (FN + FP + IDSW) / annotations, at IoU 0.5, where an
  identity switch (IDSW) is an annotated person matched to a different
  track than when last matched. MOTA is dominated by detection.
- **IDF1**: the F1 of detections whose track is the one track globally
  assigned to the annotated identity (one to one, over the whole clip), at
  IoU 0.5. It measures how long each person keeps one ID.

``ClipTally`` scores one clip; tallies add up (``combine``) the way TrackEval
combines sequences, so pooled numbers are not means of per-clip ratios.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..tracking.matching import iou

ALPHAS = np.arange(0.05, 0.99, 0.05)
EPS = np.finfo(float).eps
CLEAR_IOU = 0.5


@dataclass
class FrameIds:
    """One frame: annotated IDs and boxes, tracker IDs and boxes."""

    gt_ids: np.ndarray
    gt_boxes: np.ndarray
    tr_ids: np.ndarray
    tr_boxes: np.ndarray


@dataclass
class ClipTally:
    """Counts from which every metric is computed; additive over clips."""

    frames: int = 0
    gt_dets: int = 0
    tr_dets: int = 0
    gt_ids: int = 0
    tr_ids: int = 0
    # HOTA, per alpha.
    hota_tp: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    hota_fn: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    hota_fp: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    #: AssA times TP, so that it can be pooled weighted by TP.
    ass_tp: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    loc_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    # CLEAR.
    clr_tp: int = 0
    clr_fn: int = 0
    clr_fp: int = 0
    idsw: int = 0
    #: Times an annotated person is matched again after a frame unmatched.
    frag: int = 0
    motp_sum: float = 0.0
    # Identity.
    idtp: int = 0

    def __add__(self, other: ClipTally) -> ClipTally:
        out = ClipTally()
        for name in self.__dataclass_fields__:
            setattr(out, name, getattr(self, name) + getattr(other, name))
        return out

    def summary(self) -> dict:
        det_a = self.hota_tp / np.maximum(1.0, self.hota_tp + self.hota_fn + self.hota_fp)
        ass_a = self.ass_tp / np.maximum(1.0, self.hota_tp)
        hota = np.sqrt(det_a * ass_a)
        det_re = self.hota_tp / np.maximum(1.0, self.hota_tp + self.hota_fn)
        det_pr = self.hota_tp / np.maximum(1.0, self.hota_tp + self.hota_fp)
        loc_a = np.maximum(1e-10, self.loc_sum) / np.maximum(1e-10, self.hota_tp)
        annotations = max(1, self.clr_tp + self.clr_fn)
        return {
            "frames": self.frames,
            "annotations": self.gt_dets,
            "track_detections": self.tr_dets,
            "gt_ids": self.gt_ids,
            "tracker_ids": self.tr_ids,
            "HOTA": float(hota.mean()),
            "DetA": float(det_a.mean()),
            "AssA": float(ass_a.mean()),
            "DetRe": float(det_re.mean()),
            "DetPr": float(det_pr.mean()),
            "LocA": float(loc_a.mean()),
            "HOTA50": float(hota[np.argmin(np.abs(ALPHAS - 0.5))]),
            "MOTA": float((self.clr_tp - self.clr_fp - self.idsw) / annotations),
            "MOTP": float(self.motp_sum / max(1, self.clr_tp)),
            "IDSW": int(self.idsw),
            "Frag": int(self.frag),
            "CLR_FN": int(self.clr_fn),
            "CLR_FP": int(self.clr_fp),
            "IDF1": float(2 * self.idtp / max(1, self.gt_dets + self.tr_dets)),
            "IDP": float(self.idtp / max(1, self.tr_dets)),
            "IDR": float(self.idtp / max(1, self.gt_dets)),
            #: Identity switches per 1000 annotated boxes.
            "IDSW_per_1000": float(1000 * self.idsw / max(1, self.gt_dets)),
        }


def combine(tallies: Iterable[ClipTally]) -> ClipTally:
    out = ClipTally()
    for t in tallies:
        out = out + t
    return out


def _dense(ids: Sequence[np.ndarray]) -> tuple[list[np.ndarray], int]:
    values = np.unique(np.concatenate([np.asarray(i, np.int64) for i in ids])) if ids else np.zeros(0, np.int64)
    lookup = {int(v): k for k, v in enumerate(values)}
    return [np.array([lookup[int(v)] for v in i], np.int64) for i in ids], len(values)


def score_clip(frames: Sequence[FrameIds]) -> ClipTally:
    gt, n_gt = _dense([f.gt_ids for f in frames])
    tr, n_tr = _dense([f.tr_ids for f in frames])
    sims = [iou(f.gt_boxes, f.tr_boxes) for f in frames]
    tally = ClipTally(frames=len(frames), gt_ids=n_gt, tr_ids=n_tr,
                      gt_dets=sum(len(g) for g in gt), tr_dets=sum(len(t) for t in tr))
    _hota(tally, gt, tr, sims, n_gt, n_tr)
    _clear(tally, gt, tr, sims, n_gt)
    _identity(tally, gt, tr, sims, n_gt, n_tr)
    return tally


def _hota(tally: ClipTally, gt, tr, sims, n_gt: int, n_tr: int) -> None:
    potential = np.zeros((n_gt, n_tr))
    gt_count = np.zeros(n_gt)
    tr_count = np.zeros(n_tr)
    for g, t, sim in zip(gt, tr, sims):
        if len(g) and len(t):
            denominator = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            share = np.where(denominator > EPS, sim / np.maximum(denominator, EPS), 0.0)
            potential[g[:, None], t[None, :]] += share
        gt_count[g] += 1
        tr_count[t] += 1
    alignment = potential / np.maximum(EPS, gt_count[:, None] + tr_count[None, :] - potential)
    matches = np.zeros((len(ALPHAS), n_gt, n_tr))
    for g, t, sim in zip(gt, tr, sims):
        if not len(g):
            tally.hota_fp += len(t)
            continue
        if not len(t):
            tally.hota_fn += len(g)
            continue
        score = alignment[g[:, None], t[None, :]] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[rows, cols] >= alpha - EPS
            n = int(ok.sum())
            tally.hota_tp[a] += n
            tally.hota_fn[a] += len(g) - n
            tally.hota_fp[a] += len(t) - n
            if n:
                tally.loc_sum[a] += sim[rows[ok], cols[ok]].sum()
                matches[a, g[rows[ok]], t[cols[ok]]] += 1
    for a in range(len(ALPHAS)):
        m = matches[a]
        ass = m / np.maximum(1.0, gt_count[:, None] + tr_count[None, :] - m)
        tally.ass_tp[a] += (m * ass).sum()


def _clear(tally: ClipTally, gt, tr, sims, n_gt: int) -> None:
    previous = np.full(n_gt, np.nan)  # last matched tracker ID
    last_step = np.full(n_gt, np.nan)  # tracker ID matched in the previous frame
    matched_before = np.zeros(n_gt, bool)
    tracked_last = np.zeros(n_gt, bool)
    for g, t, sim in zip(gt, tr, sims):
        if not len(g):
            tally.clr_fp += len(t)
            tracked_last[:] = False
            last_step[:] = np.nan
            continue
        if not len(t):
            tally.clr_fn += len(g)
            tracked_last[:] = False
            last_step[:] = np.nan
            continue
        score = 1000.0 * (t[None, :] == last_step[g][:, None]) + sim
        score[sim < CLEAR_IOU - EPS] = 0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]
        mg, mt = g[rows], t[cols]
        before = previous[mg]
        tally.idsw += int(np.sum(~np.isnan(before) & (mt != before)))
        tally.frag += int(np.sum(matched_before[mg] & ~tracked_last[mg]))
        previous[mg] = mt
        matched_before[mg] = True
        tracked_last[:] = False
        tracked_last[mg] = True
        last_step[:] = np.nan
        last_step[mg] = mt
        tally.clr_tp += len(rows)
        tally.clr_fn += len(g) - len(rows)
        tally.clr_fp += len(t) - len(rows)
        tally.motp_sum += float(sim[rows, cols].sum())


def _identity(tally: ClipTally, gt, tr, sims, n_gt: int, n_tr: int) -> None:
    counts = np.zeros((n_gt, n_tr))
    for g, t, sim in zip(gt, tr, sims):
        if len(g) and len(t):
            ok = sim >= CLEAR_IOU - EPS
            rows, cols = np.nonzero(ok)
            np.add.at(counts, (g[rows], t[cols]), 1)
    if counts.size:
        rows, cols = linear_sum_assignment(-counts)
        tally.idtp += int(counts[rows, cols].sum())
