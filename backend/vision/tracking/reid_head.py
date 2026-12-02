"""A small projection of DINOv2 person features that tells players apart.

DINOv2's features (``appearance``) were learnt without labels on general
images; two players of one team, in one kit, come out close. ``ReidHead``
is a two-layer network trained on SoccerNet GSR identities
(``evaluation.reid_train``) to bring crops of one player together and push
other players, teammates above all, apart: batch-hard triplet loss over
players of one clip at a time, so every batch's hardest negatives share a
kit. The backbone stays frozen; only the head (about 0.2 M weights) is
trained, on the CPU in minutes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ReidHead:
    """The trained projection, applied with numpy (``apply``)."""

    def __init__(self, weights: dict[str, np.ndarray], info: dict | None = None) -> None:
        self.w1, self.b1 = weights["w1"], weights["b1"]
        self.w2, self.b2 = weights["w2"], weights["b2"]
        self.info = info or {}

    @property
    def in_dim(self) -> int:
        return int(self.w1.shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.w2.shape[0])

    def apply(self, raw: np.ndarray) -> np.ndarray:
        """``(N, 768)`` raw features to ``(N, out_dim)`` L2-normalised embeddings."""
        x = np.asarray(raw, np.float32).reshape(-1, self.in_dim)
        h = np.maximum(x @ self.w1.T + self.b1, 0.0)
        y = h @ self.w2.T + self.b2
        return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)

    def save(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)
        path.with_suffix(".json").write_text(json.dumps(self.info, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ReidHead:
        import json

        path = Path(path)
        with np.load(path) as data:
            weights = {k: data[k].astype(np.float32) for k in ("w1", "b1", "w2", "b2")}
        meta = path.with_suffix(".json")
        info = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
        return cls(weights, info)
