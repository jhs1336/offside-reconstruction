"""Getting what the installed app needs: downloads that are cut off, damaged or refused, what an update fetches, and the
page that says how it goes."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = ROOT / "deploy" / "desktop"
sys.path.insert(0, str(DESKTOP))

import launch  # noqa: E402
import set_up  # noqa: E402
import waiting  # noqa: E402
from set_up import SetUp, SetUpFailed, kind_for  # noqa: E402


class Files(BaseHTTPRequestHandler):
    """A server for ``files``. ``faults``: what goes wrong the next times a file is asked for."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        name, server = self.path.lstrip("/"), self.server
        said = self.headers.get("Range")
        server.asked.append((name, said))
        fault = server.faults.get(name, []).pop(0) if server.faults.get(name) else None
        data = server.files.get(name)
        if data is None or isinstance(fault, int):
            self.send_response(404 if data is None else fault)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        ranged = said and fault != "no ranges"
        start, end = (int(n) for n in said.split("=")[1].split("-")) if ranged else (0, len(data) - 1)
        data = data[:end + 1]
        self.send_response(206 if ranged else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if fault == "cut off":
            self.wfile.write(data[start:start + (len(data) - start) // 3])
            self.wfile.flush()
            self.close_connection = True
            return self.connection.close()
        self.wfile.write(bytes(len(data) - start) if fault == "damaged" else data[start:])


@pytest.fixture
def server():
    made = ThreadingHTTPServer(("127.0.0.1", 0), Files)
    made.files, made.faults, made.asked = {}, {}, []
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield made
    made.shutdown()
    made.server_close()


class Told:
    """A page with the answers written down before."""

    def __init__(self, *answers) -> None:
        self.answers, self.asked, self.shown = list(answers), [], []

    def show(self, title, text=(), done=None, total=0) -> None:
        self.shown.append((title, done, total))

    def ask(self, title, text=(), buttons=(), options=(), chosen=None, bad=False):
        self.asked.append({"title": title, "text": list(text), "options": list(options), "chosen": chosen, "buttons": [b for b, _ in buttons]})
        if not self.answers:
            raise AssertionError(f"Nobody expected to be asked: {title} {list(text)}")
        return self.answers.pop(0)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return out.getvalue()


@pytest.fixture
def app(tmp_path: Path, server, monkeypatch):
    """An installed app whose downloads are on ``server``, and whose pip only writes down what it is asked."""
    root = tmp_path / "app"
    (root / "python" / "Lib" / "site-packages").mkdir(parents=True)
    monkeypatch.setattr(set_up, "graphics_cards", lambda: ["Intel(R) Arc(TM) 130V GPU (8GB)"])

    def put(version: str, packages: dict[str, dict[str, bytes]], models: dict[str, bytes], small: dict[str, bytes] | None = None):
        def listed(file: str, data: bytes, **more) -> dict:
            server.files[file] = data
            return {"file": file, "url": f"http://127.0.0.1:{server.server_port}/{file}", "sha256": _sha(data), "size": len(data), **more}

        contents = {"version": version, "packages": {
            kind: [listed(f"{name}-{version}-{kind}.whl", data, name=name) for name, data in its.items()] for kind, its in packages.items()},
            "models": [listed(name.replace("/", "-"), data, paths=[name]) for name, data in models.items()]}
        if small:
            contents["models"].append(listed("small.zip", _zip(small), paths=sorted(small), unpack=True))
        (root / set_up.CONTENTS).write_text(json.dumps(contents), encoding="utf-8")
        made = SetUp(root, root / "python" / "python.exe")
        made.ran = []
        made._pip = lambda args, where, *rest: made.ran.append((args[0], [a for a in args[1:] if not a.startswith("--")],
                                                                sorted(p.name for p in where.iterdir())))
        made.check = lambda kind, page: "Arc" if kind == "xpu" else None
        return made

    monkeypatch.setattr(set_up, "PIECE", 16_000)
    monkeypatch.setattr(set_up.time, "sleep", lambda s: None)
    monkeypatch.setattr(threading.Event, "wait", _quick(threading.Event.wait))
    return put


def _quick(usual):
    return lambda self, timeout=None: usual(self, None if timeout is None else min(timeout, 0.01))


WHEEL = {name: _zip({f"{name}.py": name.encode() * 50}) for name in ("torch", "numpy", "old")}
PACKAGES = {kind: {"torch": WHEEL["torch"] + kind.encode(), "numpy": WHEEL["numpy"]} for kind in set_up.KINDS}
MODELS = {"ball/ball.pt": b"ball" * 5000, "pose/pose.onnx": b"pose" * 9000}


# --- which computer -------------------------------------------------------------------


@pytest.mark.parametrize(("cards", "kind"), [
    (["Intel(R) Arc(TM) 130V GPU (8GB)"], "xpu"),
    (["Intel(R) UHD Graphics 620"], "cpu"),
    (["Intel(R) UHD Graphics 770", "NVIDIA GeForce RTX 4060 Laptop GPU"], "cu128"),
    (["Intel(R) Arc(TM) A770 Graphics", "NVIDIA GeForce RTX 3060"], "cu128"),
    (["AMD Radeon RX 7800 XT"], "cpu"),
    (["Microsoft Basic Display Adapter"], "cpu"),
    ([], "cpu"),
])
def test_what_to_get_goes_by_the_card(cards, kind) -> None:
    found, card = kind_for(cards)
    assert found == kind and (card in cards) == (kind != "cpu")


# --- getting it -----------------------------------------------------------------------


def test_the_first_start_gets_everything_and_the_next_one_nothing(app, server) -> None:
    it = app("1.0", PACKAGES, MODELS, {"reid/head.json": b"{}", "torch/hub/x.py": b"1"})
    page = Told(("go", "xpu"))
    it.run(page)
    asked, = page.asked
    assert asked["chosen"] == "xpu" and "Arc" in asked["text"][-1]
    assert [o["id"] for o in asked["options"]] == ["cu128", "xpu", "cpu"] and all(o["size"] > 0 for o in asked["options"])
    assert {name for name, _ in server.asked} == {"torch-1.0-xpu.whl", "numpy-1.0-xpu.whl", "ball-ball.pt", "pose-pose.onnx", "small.zip"}
    for path, data in (*MODELS.items(), ("reid/head.json", b"{}"), ("torch/hub/x.py", b"1")):
        assert (it.app / "models" / path).read_bytes() == data
    assert it.ran == [("install", ["torch-1.0-xpu.whl", "numpy-1.0-xpu.whl"], ["numpy-1.0-xpu.whl", "torch-1.0-xpu.whl"])]
    assert it.runs_on == "xpu" and not (it.app / set_up.DOWNLOADS).exists()
    server.asked.clear()
    it.run(Told())
    assert server.asked == [] and len(it.ran) == 1


def test_an_update_gets_only_what_has_changed(app, server) -> None:
    app("1.0", {k: {**p, "old": WHEEL["old"]} for k, p in PACKAGES.items()}, {**MODELS, "ball/other.pt": b"other" * 99}).run(Told(("go", "xpu")))
    server.asked.clear()
    newer = {k: {**p, "numpy": WHEEL["numpy"] + b"2"} for k, p in PACKAGES.items()}
    it = app("1.1", newer, {**MODELS, "ball/ball.pt": b"better" * 5000})
    page = Told()  # which card there is, is known
    it.run(page)
    assert {name for name, _ in server.asked} == {"numpy-1.1-xpu.whl", "ball-ball.pt"}
    assert [(what, names) for what, names, _ in it.ran] == [("uninstall", ["old"]), ("install", ["numpy-1.1-xpu.whl"])]
    assert (it.app / "models/ball/ball.pt").read_bytes() == b"better" * 5000
    assert (it.app / "models/pose/pose.onnx").read_bytes() == MODELS["pose/pose.onnx"]
    assert not (it.app / "models/ball/other.pt").exists()  # no longer used


def test_another_card_can_be_chosen_later(app, server) -> None:
    app("1.0", PACKAGES, MODELS).run(Told(("go", "xpu")))
    it = app("1.0", PACKAGES, MODELS)
    server.asked.clear()
    page = Told(("back", "xpu"))
    it.run(page, choose=True)
    assert page.asked[0]["buttons"] == ["go", "back"] and it.runs_on == "xpu" and server.asked == []
    it.run(Told(("go", "cpu")), choose=True)
    assert it.runs_on == "cpu" and {name for name, _ in server.asked} == {"torch-1.0-cpu.whl"}


def test_a_download_that_is_cut_off_goes_on_where_it_was(app, server) -> None:
    it = app("1.0", PACKAGES, MODELS)
    server.faults = {"ball-ball.pt": ["cut off", "cut off"], "pose-pose.onnx": [503, "cut off", "no ranges"]}
    it.run(Told(("go", "xpu")))
    asked = {name: [said for n, said in server.asked if n == name] for name in server.faults}
    # 20,000 and 36,000 bytes, in 2 and 3 pieces: whatever was cut off went on, and did not start again.
    assert len(asked["ball-ball.pt"]) == 2 + 2 and len(asked["pose-pose.onnx"]) == 3 + 2
    assert len({*asked["ball-ball.pt"]}) == 4
    for path, data in MODELS.items():
        assert (it.app / "models" / path).read_bytes() == data


def test_it_goes_on_after_the_app_was_closed(app, server) -> None:
    it = app("1.0", PACKAGES, MODELS)
    folder = it.app / set_up.DOWNLOADS
    folder.mkdir()
    half = MODELS["pose/pose.onnx"][:20_000]
    for n in (0, 1):
        (folder / f"{_sha(MODELS['pose/pose.onnx'])}.{n}.part").write_bytes(half[n * 16_000:(n + 1) * 16_000])
    (folder / f"{'0' * 64}.0.part").write_bytes(b"of a version nobody has any more")
    it._note(chosen="cu128")
    it.check = lambda kind, page: "GeForce"
    page = Told(("go", "cu128"))
    it.run(page)
    asked, = page.asked
    # It goes on with what was chosen, and says how much is left.
    assert asked["chosen"] == "cu128" and "interrupted" in asked["text"][0]
    assert next(o for o in asked["options"] if o["id"] == "cu128")["size"] == it.to_do("cu128").size + sum(
        f["size"] for f in (*it.contents["packages"]["cu128"], *it.contents["models"])) - len(half)
    assert {said for name, said in server.asked if name == "pose-pose.onnx"} == {"bytes=20000-31999", "bytes=32000-35999"}
    assert (it.app / "models/pose/pose.onnx").read_bytes() == MODELS["pose/pose.onnx"]


def test_a_damaged_file_is_never_used(app, server) -> None:
    it = app("1.0", PACKAGES, MODELS)
    server.faults = {"ball-ball.pt": ["damaged"]}
    it.run(Told(("go", "xpu")))  # once can be the line: it is fetched again
    assert (it.app / "models/ball/ball.pt").read_bytes() == MODELS["ball/ball.pt"]

    it = app("1.1", PACKAGES, {**MODELS, "ball/ball.pt": b"new" * 7000})
    server.faults = {"ball-ball.pt": ["damaged"] * 4}
    page = Told(("again", None))
    it.run(page)
    assert "not what it should be" in page.asked[0]["text"][0]
    assert (it.app / "models/ball/ball.pt").read_bytes() == b"new" * 7000


def test_without_a_connection_it_says_so_and_can_be_tried_again(app, server) -> None:
    it = app("1.0", PACKAGES, MODELS)
    server.faults = {"ball-ball.pt": [503] * 2 * set_up.TRIES}
    page = Told(("go", "xpu"), ("again", None))
    it.run(page)
    assert "internet connection" in page.asked[1]["text"][0]
    assert it.runs_on == "xpu"


def test_what_is_not_there_any_more_is_said(app, server) -> None:
    it = app("1.0", PACKAGES, MODELS)
    del server.files["ball-ball.pt"]
    with pytest.raises(SetUpFailed, match="newer version"):
        it.get("xpu", Told())


def test_it_does_not_start_without_room(app, monkeypatch) -> None:
    it = app("1.0", PACKAGES, MODELS)
    free = iter([10, 10**12])
    monkeypatch.setattr(set_up.shutil, "disk_usage", lambda p: set_up.shutil._ntuple_diskusage(0, 0, next(free, 10**12)))
    page = Told(("go", "xpu"), ("again", None), ("go", "xpu"))
    it.run(page)
    assert page.asked[1]["title"] == "There is not enough room"


def test_a_card_that_does_not_work_can_be_gone_on_without(app) -> None:
    it = app("1.0", PACKAGES, MODELS)
    it.check = lambda kind, page: None
    page = Told(("go", "xpu"), ("again", None), ("cpu", None))
    it.run(page)
    assert [a["title"] for a in page.asked[1:]] == ["The graphics card cannot be used"] * 2
    assert it.runs_on == "cpu"


def test_what_does_not_load_is_tried_again_at_the_next_start_too(app, server) -> None:
    it, works = app("1.0", PACKAGES, MODELS), []

    def check(kind, page):
        if not works:
            raise set_up.DoesNotLoad("cv2 could not be loaded")
        return "Arc"

    it.check = check
    page = Told(("go", "xpu"), ("again", None), ("fresh", None))

    def answer(*args, usual=page.ask, **kwargs):
        if len(page.asked) == 2:
            works.append(True)
        return usual(*args, **kwargs)

    page.ask = answer
    it.run(page)
    assert len([n for n, _ in server.asked if n.startswith("torch")]) == 2  # only when that was asked for
    it._note(works=False)  # an update was put in place, and the computer went off before it was tried
    seen = []
    it.check = lambda kind, page: seen.append(kind) or "Arc"
    it.run(Told())
    assert seen == ["xpu"]


# --- the page -------------------------------------------------------------------------


@pytest.fixture
def page():
    listener = launch.listen(0)
    made = waiting.Page(listener, "The app")
    yield made
    made.close()
    listener.close()


def _ask(page, path: str, body: object = None, **headers) -> tuple[int, dict, object]:
    request = urllib.request.Request(f"http://127.0.0.1:{page.port}{path}", headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request, timeout=5) as answer:
            data = answer.read()
            return answer.status, dict(answer.headers), json.loads(data) if path.startswith(("/setup", "/api")) else data
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), None


def test_the_page_shows_what_goes_on_and_takes_the_answer(page) -> None:
    status, headers, text = _ask(page, "/")
    assert status == 200 and b"/setup/state" in text and headers["X-Frame-Options"] == "DENY" and headers["Cache-Control"] == "no-store"
    page.show("Downloading", ["Wait"], 25, 100)
    assert _ask(page, "/setup/state")[2] == {"name": "The app", "title": "Downloading", "text": ["Wait"],
                                            "progress": {"done": 25, "total": 100, "left_s": None}}
    assert _ask(page, "/api/features")[0] == 503  # the app itself is not there yet
    answers = []
    asking = threading.Thread(target=lambda: answers.append(page.ask("Which?", options=[{"id": "a", "name": "A"}], buttons=[("go", "Go")])))
    asking.start()
    while "question" not in (now := _ask(page, "/setup/state")[2]):
        time.sleep(0.01)
    for wrong in ({"button": "go", "option": "b"}, {"button": "stop", "option": "a"}, {"button": "go", "option": "a", "question": 99}):
        assert _ask(page, "/setup/answer", {"question": now["question"], **wrong})[0] == 409
    assert _ask(page, "/setup/answer", ["nonsense"])[0] == 422
    assert _ask(page, "/setup/answer", {"question": now["question"], "button": "go", "option": "a"})[0] == 200
    asking.join(5)
    assert answers == [("go", "a")]


def test_no_other_page_can_answer_for_the_user(page) -> None:
    for headers in ({"Origin": "https://example.com"}, {"Host": "evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
        assert _ask(page, "/setup/answer", {"question": 1, "button": "go"}, **headers)[0] == 403
        assert _ask(page, "/setup/state", **headers)[0] == 403


def test_the_installer_can_end_it_while_it_asks_or_works(page) -> None:
    ended = []

    def work() -> None:
        try:
            page.ask("Which?")
        except waiting.Stopped:
            ended.append(True)

    asking = threading.Thread(target=work)
    asking.start()
    assert _ask(page, "/api/app/stop", {})[0] == 202
    asking.join(5)
    assert ended
    with pytest.raises(waiting.Stopped):
        page.show("Downloading")


def test_the_time_left_goes_by_the_last_seconds(page, monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(waiting.time, "monotonic", lambda: now[0])
    for done in (0, 10, 20, 30, 40):
        page.show("Downloading", (), done, 100)
        now[0] += 1
    assert page.state()["progress"]["left_s"] == pytest.approx(6.0)


def test_none_of_it_needs_a_package() -> None:
    """It runs before any is installed: -S leaves them out."""
    code = f"import sys; sys.path[:0] = [{str(DESKTOP)!r}, {str(ROOT)!r}]; import launch"
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True)
