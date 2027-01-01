"""Which requests the desktop app answers: those of its own page, and no other page's."""

from __future__ import annotations

import pytest

from backend.api.own_page import hosts_at, is_own

HOSTS = hosts_at(8765)
OWN = {"host": "127.0.0.1:8765"}


@pytest.mark.parametrize(("method", "path", "headers"), [
    ("GET", "/api/projects", {"sec-fetch-site": "same-origin"}),
    ("DELETE", "/api/projects/x", {"sec-fetch-site": "same-origin", "origin": "http://127.0.0.1:8765"}),
    # Typed in the address bar, or opened by the launcher.
    ("GET", "/", {"sec-fetch-site": "none", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
    # A program that is not a browser.
    ("POST", "/api/app/stop", {}),
    # A link to the app on another page opens it.
    ("GET", "/", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
])
def test_its_own_page_and_programs_are_answered(method, path, headers) -> None:
    assert is_own(method, path, {**OWN, **headers}, HOSTS)
    assert is_own("GET", "/", {"host": "localhost:8765", "origin": "http://localhost:8765"}, HOSTS)


@pytest.mark.parametrize(("method", "path", "headers"), [
    ("GET", "/api/projects", {"sec-fetch-site": "cross-site"}),  # a picture or a script on another page
    ("GET", "/api/projects", {"origin": "https://example.com"}),
    ("POST", "/api/app/stop", {"origin": "https://example.com", "sec-fetch-site": "cross-site"}),
    ("POST", "/api/app/stop", {"origin": "null"}),  # a page in a frame without an address
    ("POST", "/api/app/stop", {"origin": "http://127.0.0.1:3000", "sec-fetch-site": "same-site"}),  # another program's page here
    ("POST", "/", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),  # a form
    ("GET", "/api/projects/x/export", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}),
    ("GET", "/", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "iframe"}),
    # An address of somebody else's that leads to this computer: the browser takes it for that page's own.
    ("GET", "/api/projects", {"host": "evil.example:8765", "sec-fetch-site": "same-origin", "origin": "http://evil.example:8765"}),
    ("GET", "/api/projects", {"host": "127.0.0.1:9999"}),
    ("GET", "/api/projects", {"host": ""}),
])
def test_other_pages_are_refused(method, path, headers) -> None:
    assert not is_own(method, path, {**OWN, **headers}, HOSTS)
