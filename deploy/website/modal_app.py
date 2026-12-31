"""The website's backend on Modal: a starting point, to measure what an
incident costs there (see README.md beside it).

    modal deploy deploy/website/modal_app.py

It does not build yet: ``uv.lock`` covers Windows only. It is private, and
one GPU at most runs at a time, whoever asks. Keep both until there are
limits for each visitor: a public address could start any number of GPUs.
"""

from __future__ import annotations

from pathlib import Path

import modal

APP = "/app"  # the repository's folders, as the code expects to find them
# Modal imports this file inside the container too, where the repository is not.
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(APP)

app = modal.App("offside-reconstruction")
#: Every model's weights: put there once, read by each container.
models = modal.Volume.from_name("offside-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    # Without the "spotter" extra: T-DEED is not part of what is released.
    .uv_sync(str(ROOT), extras=["cu128", "body3d"])
    .env({"OFFSIDE_EDITION": "website", "PYTHONPATH": APP, "HF_HOME": f"{APP}/models/huggingface"})
    .add_local_dir(ROOT / "backend", f"{APP}/backend", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "third_party" / "sam_3d_body", f"{APP}/third_party/sam_3d_body", ignore=["**/__pycache__"])
)


@app.function(
    image=image,
    gpu="L4",
    # Guesses, to be measured: both are paid for as well as the GPU.
    cpu=4,
    memory=16384,
    volumes={f"{APP}/models": models},
    # Jobs and projects are in this one container's memory and on its disk.
    max_containers=1,
    scaledown_window=300,  # seconds without a request before it stops; what it made goes with it
    timeout=600,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(requires_proxy_auth=True)
def serve():
    from backend.api.main import app as backend

    return backend
