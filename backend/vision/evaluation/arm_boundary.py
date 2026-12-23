"""Which vertices of the body model are arm, for offside: works out again
the constants of ``backend.vision.offside.body_parts`` and compares them.

    uv run --no-sync python -m backend.vision.evaluation arm-boundary

On SAM 3D Body's rest pose (the MHR body model with its mean skeleton, arms
held away from the body): going up the mesh, the height at which the arm
and the torso first join is the bottom of the armpit. The arm is what lies
beyond the plane through that point square to the upper arm, of the
vertices that move with the arm's bones. Needs SAM 3D Body's weights
already downloaded; exits with 1 when the stored constants differ.
"""

from __future__ import annotations

import numpy as np

SKINNING = "character_torch.linear_blend_skinning."
#: The arms' joints in MHR's skeleton (clavicle excluded), found by where
#: their vertices lie on the rest body.
ARM_JOINTS = {"right": range(39, 75), "left": range(75, 111)}


def _rest_body(shape: tuple[float, ...] = ()):
    """The rest body's vertices (m), 70 keypoints, faces and skin weights.
    ``shape``: its first shape parameters, the others zero."""
    import torch
    from huggingface_hub import snapshot_download

    from ..reconstruction.sam3d import VARIANTS

    folder = snapshot_download(repo_id=VARIANTS["sam-3d-body-dinov3"], local_files_only=True)
    checkpoint = torch.load(f"{folder}/model.ckpt", map_location="cpu", mmap=True, weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)

    def get(name):
        return next(v for k, v in state.items() if k.endswith(f"head_pose.{name}")).clone()

    scale, mapping, faces = get("scale_mean").float(), get("keypoint_mapping").float(), get("faces").numpy()
    del checkpoint, state
    model = torch.jit.load(f"{folder}/assets/mhr_model.pt", map_location="cpu")
    identity = torch.zeros(1, 45)
    identity[0, :len(shape)] = torch.tensor(shape)
    with torch.no_grad():
        v, skeleton = model(identity, torch.cat([torch.zeros(1, 136), scale[None]], 1), torch.zeros(1, 72))
    v, joints = v[0] / 100, skeleton[0, :, :3] / 100
    keypoints = (mapping @ torch.cat([v, joints]))[:70].numpy()
    tensors = {k: t.numpy() for k, t in [*model.named_buffers(), *model.named_parameters()] if "skin" in k}

    def skin(name):
        return next(t for k, t in tensors.items() if k.endswith(name))

    weights = np.zeros((len(v), len(joints)))
    np.add.at(weights, (skin("vert_indices_flattened"), skin("skin_indices_flattened")),
              skin("skin_weights_flattened"))
    return v.numpy().astype(np.float64), keypoints.astype(np.float64), faces, weights


def arms(v, keypoints, faces, weights) -> tuple[np.ndarray, dict[str, float]]:
    """The arm's vertices ``(V,)`` bool, and each armpit's place along its
    upper arm (0 shoulder, 1 elbow)."""
    from ..reconstruction.mhr import MHR_INDEX

    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    top = v[edges, 1].max(axis=1)
    arm, fractions = np.zeros(len(v), bool), {}
    for side, joints in ARM_JOINTS.items():
        shoulder, elbow, hip = (keypoints[MHR_INDEX[f"{side}_{n}"]] for n in ("shoulder", "elbow", "hip"))
        start, torso = (int(np.linalg.norm(v - p, axis=1).argmin()) for p in (elbow, hip))
        parent = np.arange(len(v))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for k in np.argsort(top, kind="stable"):
            a, b = edges[k]
            parent[find(a)] = find(b)
            if find(start) == find(torso):
                break
        armpit = v[a if v[a, 1] > v[b, 1] else b]
        length = np.linalg.norm(elbow - shoulder)
        axis = (elbow - shoulder) / length
        cut = (armpit - shoulder) @ axis
        fractions[side] = float(cut / length)
        arm |= (weights[:, list(joints)].sum(axis=1) > 0.5) & ((v - shoulder) @ axis > cut)
    return arm, fractions


def runs(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return tuple((int(a), int(b)) for a, b in edges.reshape(-1, 2))


def main(args) -> int:
    from ..offside.body_parts import ARMPIT_FRACTION, MHR_ARMS, MHR_VERTICES

    v, keypoints, faces, weights = _rest_body()
    arm, fractions = arms(v, keypoints, faces, weights)
    print(f"{len(v)} vertices, {arm.sum()} of them arm: {runs(arm)}")
    print("Armpit along the upper arm: " + ", ".join(f"{s} {f:.3f}" for s, f in fractions.items()))
    same = (len(v) == MHR_VERTICES and runs(arm) == MHR_ARMS
            and all(abs(f - ARMPIT_FRACTION) < 0.01 for f in fractions.values()))
    print("The stored constants match." if same else f"The stored constants differ: {MHR_ARMS}, {ARMPIT_FRACTION}")
    return 0 if same else 1


def add_parser(sub) -> None:
    p = sub.add_parser("arm-boundary", help="Work out again which vertices of the body model are arm, for offside.")
    p.set_defaults(func=main)
