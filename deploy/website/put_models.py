"""Puts the models the website uses in the Modal volume its backend reads.

    modal run deploy/website/put_models.py

Which they are is in ``deploy/models.py``. A file that is there already is not
sent again.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy.models import found  # noqa: E402

ID = json.loads((ROOT / "app-name.json").read_text(encoding="utf-8"))["id"]

app = modal.App(f"{ID}-put-models")


@app.local_entrypoint()
def put(dry_run: bool = False) -> None:
    files = found()
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files.values()) / 1e9:.2f} GB")
    if dry_run:
        for name, path in files.items():
            print(f"{path.stat().st_size / 1e6:9.2f} MB  /{name}")
        return
    volume = modal.Volume.from_name(f"{ID}-models", create_if_missing=True)
    with volume.batch_upload(force=True) as batch:
        for name, path in files.items():
            batch.put_file(path, f"/{name}")
    print("Done.")
