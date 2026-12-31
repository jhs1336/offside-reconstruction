"""The website's backend on Modal (see README.md beside it).

    modal run deploy/website/put_models.py      # once, and after a new model
    modal deploy deploy/website/modal_app.py

Each visitor has a session, and each session a container to itself, as jobs and
projects are in the container's memory and on its disk. It stays for as long
as the session does. The next session can be given the same container;
``serve.py`` sees to it that nothing of the last one is left.

It is private: only this account can start a session, and at most
``MOST_VISITORS`` GPUs run at a time. Visitors come in through the Worker
(worker/), which has a token of the account and keeps to each one's limits.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

APP = "/app"  # the repository's folders, as the code expects to find them
MODELS = f"{APP}/models"
PORT = 8000
#: The first of these there is. Modal can be out of L4s for a long time, and a visitor does not wait for one.
GPUS = ["L4", "A10"]
#: The Worker knows it too, so that it can say that there is no room (worker/wrangler.jsonc).
MOST_VISITORS = 4
# Modal imports this file inside the container too, where the repository is not.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if modal.is_local() else Path(APP)
#: What the app is called here follows app-name.json, like everything else.
ID = json.loads((ROOT / "app-name.json").read_text(encoding="utf-8"))["id"]

app = modal.App(ID)
#: Every model's weights (put_models.py), read by each container.
models = modal.Volume.from_name(f"{ID}-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    # Without the "spotter" extra: T-DEED is not part of what is released.
    .uv_sync(str(ROOT), extras=["cu128", "body3d"])
    .env({
        "OFFSIDE_EDITION": "website",
        "PYTHONPATH": APP,
        "HF_HOME": f"{MODELS}/huggingface",
        "TORCH_HOME": f"{MODELS}/torch",
        # A model that is not in the volume is an error, not a download by each visitor.
        "HF_HUB_OFFLINE": "1",
    })
    .add_local_file(ROOT / "app-name.json", f"{APP}/app-name.json")
    .add_local_file(HERE / "serve.py", f"{APP}/serve.py")
    .add_local_file(HERE / "runs-models.json", f"{APP}/runs-models.json")
    .add_local_dir(ROOT / "backend", f"{APP}/backend", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "third_party" / "sam_3d_body", f"{APP}/third_party/sam_3d_body", ignore=["**/__pycache__"])
)


def gpu_ready(tries: int = 10) -> str:
    """The GPU's name, once it answers. On some of Modal's L4s it does not at
    first (their troubleshooting page), and the backend would quietly run on
    the processor. If it never does, the container stops and another starts."""
    cuda = ctypes.CDLL("libcuda.so.1")
    for _ in range(tries):
        if cuda.cuInit(0) == 0:
            name = ctypes.create_string_buffer(100)
            cuda.cuDeviceGetName(name, 100, 0)
            return name.value.decode()
        time.sleep(0.5)
    raise RuntimeError("The GPU does not answer.")


@app.server(
    image=image,
    gpu=GPUS,
    cpu=4,
    memory=16384,
    volumes={MODELS: models.with_mount_options(read_only=True)},
    port=PORT,
    max_concurrency=1,  # sessions in one container
    max_containers=MOST_VISITORS,
    scaledown_window=2,  # seconds it stays once its session has ended: the shortest there is
    startup_timeout=180,
    # What a visitor uploads is read here: nothing else of the account is within reach.
    restrict_modal_access=True,
)
@modal.sessioned()
class Backend:
    @modal.enter()
    def start(self) -> None:
        print(gpu_ready(), flush=True)
        self.server = subprocess.Popen([sys.executable, f"{APP}/serve.py", str(PORT)], cwd=APP)

    @modal.exit()
    def stop(self) -> None:
        self.server.terminate()
        self.server.wait(timeout=20)
