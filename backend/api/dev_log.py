"""The backend's last log lines, for the developer tools' Log page.

Listens to what is logged anyway, changing no level and no other handler.
Only started where the developer tools are on (``dev_access``).
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import datetime, timezone

from pydantic import BaseModel

#: Uvicorn's, which may or may not pass their lines on to the root's handlers
#: (``fastapi dev`` and uvicorn itself set them up differently).
UVICORN = ("uvicorn", "uvicorn.access")
KEPT = 3000


def _listened_to() -> list[logging.Logger]:
    """The loggers every line passes exactly one of."""
    out = [logging.getLogger()]
    for name in UVICORN:
        logger = logging.getLogger(name)
        above: logging.Logger | None = logger
        while above is not None and above not in out:
            above = above.parent if above.propagate else None
        if above is None:
            out.append(logger)
    return out


class LogLine(BaseModel):
    #: Counts up from 1 since the backend started.
    number: int
    at: datetime
    level: str
    logger: str
    text: str


class DevLog(logging.Handler):
    def __init__(self, kept: int = KEPT) -> None:
        super().__init__()
        self._lines: deque[LogLine] = deque(maxlen=kept)
        self._count = 0
        self._loggers: list[logging.Logger] = []

    def start(self) -> DevLog:
        self._loggers = _listened_to()
        for logger in self._loggers:
            logger.addHandler(self)
        return self

    def close(self) -> None:
        for logger in self._loggers:
            logger.removeHandler(self)
        self._loggers = []
        super().close()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)  # with the traceback, if there is one
        except Exception:
            self.handleError(record)
            return
        if "/api/dev/" in text and record.name == "uvicorn.access":
            return  # the developer tools' own requests
        self._count += 1
        self._lines.append(LogLine(number=self._count, at=datetime.fromtimestamp(record.created, timezone.utc),
                                   level=record.levelname, logger=record.name, text=text))

    def after(self, number: int) -> list[LogLine]:
        with self.lock:  # handle() holds it while it adds a line
            return [line for line in self._lines if line.number > number]
