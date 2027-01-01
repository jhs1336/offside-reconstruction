"""Windows' own dialog, to choose a video or a folder anywhere on the computer.

A page cannot do this: a browser tells it what is in a file, and never where
the file is. So the backend, which is on the same computer, shows the dialog
and gets the path. Only on Windows (``CAN_ASK``).

It is ``IFileOpenDialog``, called without a package. The backend has no window
and did not get the click, so Windows would put the dialog behind the browser:
it belongs to an invisible window that is above all others.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import uuid
from pathlib import Path
from typing import Literal

from .media import VIDEO_SUFFIXES

CAN_ASK = sys.platform == "win32"

_DIALOG = uuid.UUID("dc1c5a9c-e88a-4dde-a5a1-60f82a20aef7")
_I_DIALOG = uuid.UUID("d57c7288-d4ad-4768-be02-9d969532d960")
#: Windows remembers the last folder by these: one for videos, one for folders.
_MEMORY = {"video": uuid.UUID("5a1f6c0e-6a53-4d0c-9f0b-3c3f0f6b7a01"),
           "folder": uuid.UUID("5a1f6c0e-6a53-4d0c-9f0b-3c3f0f6b7a02")}
_CANCELLED = 0x800704C7
_IS_A_PATH = 0x80058000  # SIGDN_FILESYSPATH
# IFileOpenDialog's functions, and IShellItem's, by their place in the list.
_RELEASE, _SHOW, _FILE_TYPES, _SET_OPTIONS, _GET_OPTIONS, _TITLE, _OK_LABEL, _RESULT, _CLIENT = 2, 3, 4, 9, 10, 17, 18, 20, 24
_DISPLAY_NAME = 5
_FOLDERS, _REAL_FILES, _IS_THERE, _NO_CHANGE_OF_FOLDER = 0x20, 0x40, 0x1800, 0x8


class DialogOpen(RuntimeError):
    """There is one on the screen already."""


_one_at_a_time = threading.Lock()


def ask(kind: Literal["video", "folder"], title: str, button: str) -> Path | None:
    """What the user chooses (``None``: nothing). Waits for as long as they take."""
    if not CAN_ASK:
        raise OSError("There is no such dialog on this system.")
    if not _one_at_a_time.acquire(blocking=False):
        raise DialogOpen
    answer: list[Path | None | BaseException] = []

    def run() -> None:
        try:
            answer.append(_ask(kind, title, button))
        except BaseException as exc:  # noqa: BLE001 - raised again below, where it was asked
            answer.append(exc)

    try:
        # A thread of its own: what COM and Windows are told here holds for the whole thread.
        thread = threading.Thread(target=run, name="file-dialog", daemon=True)
        thread.start()
        thread.join()
    finally:
        _one_at_a_time.release()
    if isinstance(answer[0], BaseException):
        raise answer[0]
    return answer[0]


def _ask(kind: str, title: str, button: str) -> Path | None:
    from ctypes import POINTER, byref, c_uint32, c_void_p, c_wchar_p

    class Filter(ctypes.Structure):
        _fields_ = [("name", c_wchar_p), ("pattern", c_wchar_p)]

    def guid(value: uuid.UUID):
        return (ctypes.c_byte * 16).from_buffer_copy(value.bytes_le)

    def call(thing, place: int, *args) -> int:
        """A function of a COM object; what it says as an unsigned number."""
        table = ctypes.cast(thing, POINTER(POINTER(c_void_p))).contents
        function = ctypes.WINFUNCTYPE(c_uint32, c_void_p, *(type(a) if not isinstance(a, ctypes.Array) else c_void_p
                                                            for a in args))(table[place])
        return function(thing, *(ctypes.cast(a, c_void_p) if isinstance(a, ctypes.Array) else a for a in args))

    def must(result: int) -> None:
        if result & 0x80000000:
            raise OSError(f"Windows could not show the dialog (0x{result:08X}).")

    ole, user = ctypes.WinDLL("ole32"), ctypes.WinDLL("user32")
    user.SetThreadDpiAwarenessContext.argtypes = [c_void_p]
    user.SetThreadDpiAwarenessContext(c_void_p(-4))  # sharp on every screen
    must(ole.CoInitializeEx(None, 0x2 | 0x4) & 0xFFFFFFFF)
    owner, dialog = None, c_void_p()
    try:
        must(ole.CoCreateInstance(guid(_DIALOG), None, 1, guid(_I_DIALOG), byref(dialog)) & 0xFFFFFFFF)
        call(dialog, _CLIENT, guid(_MEMORY[kind]))
        options = c_uint32()
        must(call(dialog, _GET_OPTIONS, ctypes.pointer(options)))
        more = _REAL_FILES | _IS_THERE | _NO_CHANGE_OF_FOLDER | (_FOLDERS if kind == "folder" else 0)
        must(call(dialog, _SET_OPTIONS, c_uint32(options.value | more)))
        call(dialog, _TITLE, c_wchar_p(title))
        call(dialog, _OK_LABEL, c_wchar_p(button))
        if kind == "video":
            patterns = ";".join(f"*{suffix}" for suffix in sorted(VIDEO_SUFFIXES))
            filters = (Filter * 2)(Filter("Videos", patterns), Filter("All files", "*.*"))
            call(dialog, _FILE_TYPES, c_uint32(2), filters)
        owner = _in_front(user, title)
        shown = call(dialog, _SHOW, c_void_p(owner))
        if shown == _CANCELLED:
            return None
        must(shown)
        item, name = c_void_p(), c_wchar_p()
        must(call(dialog, _RESULT, ctypes.pointer(item)))
        try:
            must(call(item, _DISPLAY_NAME, c_uint32(_IS_A_PATH), ctypes.pointer(name)))
            path = Path(name.value)
            ole.CoTaskMemFree(name)
        finally:
            call(item, _RELEASE)
        return path
    finally:
        if dialog:
            call(dialog, _RELEASE)
        if owner:
            user.DestroyWindow(c_void_p(owner))
        ole.CoUninitialize()


def _in_front(user, title: str) -> int | None:
    """An invisible window above all others, in the middle of the screen, that
    has the keyboard: whatever belongs to it is there too."""
    from ctypes import c_int, c_uint32, c_void_p, c_wchar_p

    topmost, tool, popup = 0x8, 0x80, 0x80000000
    user.CreateWindowExW.argtypes = [c_uint32, c_wchar_p, c_wchar_p, c_uint32, c_int, c_int, c_int, c_int,
                                     c_void_p, c_void_p, c_void_p, c_void_p]
    user.CreateWindowExW.restype = c_void_p
    width, height = user.GetSystemMetrics(0), user.GetSystemMetrics(1)
    owner = user.CreateWindowExW(topmost | tool, "Static", title, popup, width // 2, height // 2, 0, 0, None, None, None, None)
    if owner:
        # Windows gives the keyboard only to a program that has just been used. A press of Alt counts as that.
        user.keybd_event(0x12, 0, 0, 0)
        user.SetForegroundWindow(c_void_p(owner))
        user.keybd_event(0x12, 0, 2, 0)
    return owner
