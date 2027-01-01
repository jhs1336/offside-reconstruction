"""Only the app's own page may ask its backend anything.

A backend on this computer can be reached by every page open in the browser.
Without this, a page on the web could have it delete projects, or read them
after giving its own address the number of this computer. Browsers say which
page a request comes from (``Origin``, ``Sec-Fetch-Site``) and which address
it was sent to (``Host``), and a page cannot change what they say. Programs
that are not browsers say nothing of the kind and are let through: they can
read the files themselves.

For the desktop app (``deploy/desktop``), also while it is being set up, when
none of its packages are there yet: nothing here needs any.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

#: On every answer: no other page can show this one inside it, or use its files.
HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Frame-Options", "DENY"),
    ("Content-Security-Policy", "frame-ancestors 'none'"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "same-origin"),
)
REFUSED = "Only the app's own page can do this."


def hosts_at(port: int) -> frozenset[str]:
    """What this computer is called in the address of the app's page."""
    return frozenset({f"127.0.0.1:{port}", f"localhost:{port}"})


def is_own(method: str, path: str, headers: Mapping[str, str], hosts: Collection[str]) -> bool:
    """Whether a request comes from the app's own page, or from no page at
    all. ``headers`` by their names in small letters."""
    host = headers.get("host", "").lower()
    if host not in hosts:  # another name for this computer: somebody else's page
        return False
    origin = headers.get("origin")
    if origin is not None and origin.lower() != f"http://{host}":
        return False
    if headers.get("sec-fetch-site", "none") in ("same-origin", "none"):
        return True
    # A link to the app, on a page or in a message. It opens the app and does nothing else.
    return (method == "GET" and not path.startswith("/api") and headers.get("sec-fetch-mode") == "navigate"
            and headers.get("sec-fetch-dest") == "document")


class OwnPageOnly:
    """An app that answers its own page alone."""

    def __init__(self, app, hosts: Collection[str]) -> None:
        self._app, self._hosts = app, hosts

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            return await self._app(scope, receive, send)
        names = [name for name, _ in scope["headers"]]
        headers = {name.decode("latin-1"): value.decode("latin-1") for name, value in scope["headers"]}
        guards = [(name.lower().encode(), value.encode()) for name, value in HEADERS]
        # Twice the same header: it would not be known which one counts.
        twice = any(names.count(name) > 1 for name in (b"host", b"origin"))
        if scope["type"] != "http" or twice or not is_own(scope["method"], scope["path"], headers, self._hosts):
            if scope["type"] == "http":
                body = b'{"detail":"' + REFUSED.encode() + b'"}'
                await send({"type": "http.response.start", "status": 403, "headers": [
                    (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), *guards]})
                await send({"type": "http.response.body", "body": body})
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        async def guarded(message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *guards]}
            await send(message)

        await self._app(scope, receive, guarded)
