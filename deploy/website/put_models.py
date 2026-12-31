"""Puts the models the website uses in the Modal volume its backend reads.

    modal run deploy/website/put_models.py

Only what is listed here goes there, from this computer: ``models/``, the SAM
3D Body checkpoint that Hugging Face's own cache has, and the DINOv3 code it
is built with. T-DEED (``models/spotter``) is not part of what is released,
and what training leaves behind is of no use there. A file that is there
already is not sent again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
ID = json.loads((ROOT / "app-name.json").read_text(encoding="utf-8"))["id"]
HF_HOME = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
TORCH_HOME = Path(os.environ.get("TORCH_HOME") or Path.home() / ".cache" / "torch")
BODY = "hub/models--facebook--sam-3d-body-dinov3"
DINOV3 = "hub/facebookresearch_dinov3_main"

#: Where files are here, where they go in the volume, and which they are.
FILES: tuple[tuple[Path, str, tuple[str, ...]], ...] = (
    (ROOT / "models", "", (
        "ball/ball-heatmap.pt", "ball/ball-heatmap.json",
        "pose/rtmpose-l_*/**/end2end.onnx", "pose/rtmpose-l_*/**/*.json",
        "pose/synthpose-vitpose-base-hf/*.*",
        "reid/dinov2-small/*.*", "reid/reid-head.*",
        "rf_detr/rf-detr-roles-v2.pth", "rf_detr/rf-detr-roles-v2.json", "rf_detr/rf-detr-seg-medium.pt",
        "semantic_markings/semantic_markings.pt",
    )),
    (HF_HOME, "huggingface", (f"{BODY}/refs/*", f"{BODY}/snapshots/**/*.*", f"{BODY}/snapshots/**/LICENSE")),
    (TORCH_HOME, "torch", ("hub/trusted_list", f"{DINOV3}/dinov3/**/*.py", f"{DINOV3}/hubconf.py",
                           f"{DINOV3}/LICENSE.md")),
)

app = modal.App(f"{ID}-put-models")


def found() -> list[tuple[Path, str]]:
    """Every file to send, and its path in the volume."""
    out: dict[str, Path] = {}
    for folder, into, patterns in FILES:
        for pattern in patterns:
            files = [p for p in sorted(folder.glob(pattern)) if p.is_file()]
            if not files:
                raise SystemExit(f"Nothing here is {folder / pattern}. Run the app once with that model first.")
            out.update({f"/{into}/{p.relative_to(folder).as_posix()}".replace("//", "/"): p for p in files})
    return [(path, name) for name, path in out.items()]


@app.local_entrypoint()
def put(dry_run: bool = False) -> None:
    files = found()
    print(f"{len(files)} files, {sum(p.stat().st_size for p, _ in files) / 1e9:.2f} GB")
    if dry_run:
        for path, name in files:
            print(f"{path.stat().st_size / 1e6:9.2f} MB  {name}")
        return
    volume = modal.Volume.from_name(f"{ID}-models", create_if_missing=True)
    with volume.batch_upload(force=True) as batch:
        for path, name in files:
            batch.put_file(path, name)
    print("Done.")
