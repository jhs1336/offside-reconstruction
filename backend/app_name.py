"""What the app is called (``app-name.json``, at the top of the repository).

``NAME`` is what people see, and can change at any time. ``ID`` is for
folders and files: after the first release it stays as it is, or what people
have saved would be looked for in another place.
"""

from __future__ import annotations

import json
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "app-name.json"
_said = json.loads(FILE.read_text(encoding="utf-8"))
NAME: str = _said["name"]
ID: str = _said["id"]
