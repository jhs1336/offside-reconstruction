"""File-based storage of what belongs to a video rather than an incident,
under ``data/videos/<video_id>/`` (the ID comes from the file's content,
so it is the same every time the file is opened): the touch scans,
``pass_scans/<scan_id>/scan.json`` and ``chunks/<first frame>.json``, and
the ground's settings, ``field_settings.json``.
Every file is replaced atomically, and read and written under one lock:
on Windows, replacing a file that another thread has open fails (and so
does opening one being replaced), and the scan's worker writes while the
API reads.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from backend.vision.passes.models import ScanChunk

from .field_settings_models import FieldSettings
from .pass_scan_models import PassScanRecord

_VIDEO_PATTERN = re.compile(r"^vid_[0-9a-f]{32}$")
_SCAN_PATTERN = re.compile(r"^scan_[0-9a-f]{16}$")
SCAN_NAME = "scan.json"
FIELD_SETTINGS_NAME = "field_settings.json"


class ScanNotFoundError(KeyError):
    pass


def new_scan_id() -> str:
    return "scan_" + uuid.uuid4().hex[:16]


class VideoStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()

    def _scan_folder(self, video_id: str, scan_id: str) -> Path:
        # The patterns also block path traversal.
        if not _VIDEO_PATTERN.fullmatch(video_id) or not _SCAN_PATTERN.fullmatch(scan_id):
            raise ScanNotFoundError(scan_id)
        return self.root / video_id / "pass_scans" / scan_id

    def _write(self, path: Path, text: str) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_bytes(text.encode("utf-8"))
            # Windows refuses to replace a file another program (a virus
            # scanner, the indexer) holds for a moment; try a few times.
            for attempt in range(5):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def _field_path(self, video_id: str) -> Path | None:
        return self.root / video_id / FIELD_SETTINGS_NAME if _VIDEO_PATTERN.fullmatch(video_id) else None

    def get_field_settings(self, video_id: str) -> FieldSettings:
        """The video's ground settings; the defaults when none are saved."""
        path = self._field_path(video_id)
        if path is None:
            raise ValueError(f"Not a video id: {video_id!r}.")
        try:
            with self._lock:
                text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return FieldSettings(video_id=video_id)
        return FieldSettings.model_validate(json.loads(text))

    def save_field_settings(self, record: FieldSettings) -> FieldSettings:
        path = self._field_path(record.video_id)
        if path is None:
            raise ValueError(f"Not a video id: {record.video_id!r}.")
        self._write(path, record.model_dump_json(indent=2))
        return record

    def save_scan(self, record: PassScanRecord) -> PassScanRecord:
        self._write(self._scan_folder(record.video_id, record.id) / SCAN_NAME, record.model_dump_json(indent=2))
        return record

    def get_scan(self, video_id: str, scan_id: str) -> PassScanRecord:
        path = self._scan_folder(video_id, scan_id) / SCAN_NAME
        try:
            with self._lock:
                text = path.read_text(encoding="utf-8")
            return PassScanRecord.model_validate(json.loads(text))
        except FileNotFoundError:
            raise ScanNotFoundError(scan_id) from None

    def list_scans(self, video_id: str) -> list[PassScanRecord]:
        if not _VIDEO_PATTERN.fullmatch(video_id):
            return []
        folder = self.root / video_id / "pass_scans"
        out = []
        if folder.is_dir():
            for child in folder.iterdir():
                if _SCAN_PATTERN.fullmatch(child.name) and (child / SCAN_NAME).is_file():
                    out.append(self.get_scan(video_id, child.name))
        return sorted(out, key=lambda r: r.created_at, reverse=True)

    def save_chunk(self, video_id: str, scan_id: str, chunk: ScanChunk) -> None:
        folder = self._scan_folder(video_id, scan_id) / "chunks"
        self._write(folder / f"{chunk.first_frame_index:08d}.json", chunk.model_dump_json())

    def chunks(self, video_id: str, scan_id: str) -> list[ScanChunk]:
        folder = self._scan_folder(video_id, scan_id) / "chunks"
        if not folder.is_dir():
            return []
        with self._lock:
            texts = [p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.json"))]
        return [ScanChunk.model_validate(json.loads(t)) for t in texts]

    def delete_scan(self, video_id: str, scan_id: str) -> None:
        folder = self._scan_folder(video_id, scan_id)
        if not folder.is_dir():
            raise ScanNotFoundError(scan_id)
        with self._lock:
            shutil.rmtree(folder)
