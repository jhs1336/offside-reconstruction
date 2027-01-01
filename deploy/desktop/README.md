# Desktop app

For Windows 10 and 11. A small installer (16 MB) puts the app's own code in place. At the first start the app finds the graphics card and downloads what that needs, and the models. Nothing of it is public yet: see [Before the first release](#before-the-first-release).

| File | What it does |
|---|---|
| `launch.py` | Starts everything at one address, ends it, and moves the projects |
| `waiting.py`, `page.html` | The page that is there while the app is not: at the start, while it is set up, while it moves |
| `set_up.py`, `check.py` | Find the card, download, install, and try out what was installed |
| `build.py`, `installer.iss` | Make the installer ([Inno Setup](https://jrsoftware.org/isinfo.php)) |
| `put_models.py`, `models.json` | The models' files to put online, and the list of them that the installer is built with |

It runs the `desktop` edition ([`features.py`](../../backend/api/features.py)): videos open from where they are, whole matches can be searched, projects are kept, and there are no developer tools.

## Starting it from the repository

```powershell
cd apps/web; pnpm build --mode desktop; cd ../..
uv run --no-sync python deploy/desktop/launch.py
```

`--port` changes the port, `--no-browser` only says the address, and `--stop` ends the copy that is running. From the repository it uses your own packages and models and sets nothing up. It goes on until Ctrl+C.

## What is downloaded

| | Packages | Models | On the drive, about |
|---|---|---|---|
| NVIDIA graphics card (GTX 16, RTX or newer) | 3.0 GB | 3.8 GB | 14 GB |
| Intel Arc graphics | 1.4 GB | 3.8 GB | 9 GB |
| Another card, or none | 0.3 GB | 3.8 GB | 5 GB |

- **Packages** are those of `uv.lock`, from PyPI and PyTorch, with their checksums. They go into the app's own Python, which uses no other Python's packages.
- **A download that is interrupted** goes on where it was. Large files come in pieces over 8 lines, as PyTorch's server slows down each line by itself.
- **An update** fetches only the packages and models that have changed.
- **The card can be changed later** in the app: **Storage and graphics card**, at the end of the list of incidents.
- **FFmpeg** is not a download of its own. The app reads videos with PyAV, which has FFmpeg's libraries in it.
- **Intel's oneAPI is not needed**, only the graphics driver. The packages bring what PyTorch uses of it.
- **Microsoft's C++ files** are in the installer. PyTorch needs them, and a new Windows does not have them.

## Where things are

| | Folder | An update | Removing the app |
|---|---|---|---|
| Code, Python, packages, models | `%LOCALAPPDATA%\Programs\<id>` | Replaces the code, keeps the rest | Deletes it |
| Projects, imported videos, cache | `%LOCALAPPDATA%\<id>`, or the folder the user chose | Leaves it alone | Deletes the cache. Asks about the projects, and keeps them unless told to delete them |

`<id>` is in [`app-name.json`](../../app-name.json). Videos that are opened stay where they are and are not copied.

- **Moving the projects** is under **Storage and graphics card** too. The app ends, moves everything and starts again. To another drive it copies first, and the old folder counts until the copy is complete.
- **A chosen folder that is not there**, as on a drive that is not connected, is said at the start. The app does not quietly begin with an empty list.
- **What it printed** is in `log.txt` in `%LOCALAPPDATA%\<id>`.

## When it runs

- **It has no window of its own:** it opens in the browser, at `http://127.0.0.1:8765`, or the next free port.
- **It ends by itself** a minute after its last page was closed, once nothing runs any more. Starting it a second time opens the page of the first.
- **Only its own page is answered** ([`own_page.py`](../../backend/api/own_page.py)). Other web pages in the same browser cannot read or change anything, also not through an address of theirs that leads to this computer.
- **Any video on the computer** can be chosen in Windows' own dialog. Choosing it there is what allows the app to read it; otherwise it reads only the user's Videos folder and its own.

## Making the installer

Needs Windows, uv, pnpm and Visual Studio's C++ tools. Python and Inno Setup are fetched once and checked.

```powershell
uv run --no-sync python deploy/desktop/build.py --version 1.0     # about 35 seconds; deploy/desktop/build/
```

To try it before the models are online, and beside a real copy of the app:

```powershell
uv run --no-sync python deploy/desktop/put_models.py D:/models-1
uv run --no-sync python deploy/desktop/build.py --version 0.9 --id offside-try --models-at http://127.0.0.1:8799
python -m http.server 8799 --bind 127.0.0.1 --directory D:/models-1     # leave it open while the app is set up
```

`--id` gives it folders and a Start menu entry of its own. Remove it in the Windows settings, as any app.

**To fix before this is used (noted 2027-01-01):** the last command works, but is very slow. Python's own server cannot send a part of a file. The app asks for large files in pieces of 32 MB, and for each piece that server sends the file from its start: over 60 GB for the largest model alone. It needs a small server of our own that can send parts. GitHub can, so a release is not affected.

**To try it on another PC, with the models on this one:** give this PC's address in the home network instead of `127.0.0.1`, to `--models-at` and to the server's `--bind`, and let the server through the Windows firewall when it asks. Then copy the installer over and start it there. Fix the server first.

## Releasing a version

1. Keep a project of this version, which every later one is tested with. The command is at the top of [`test_older_projects.py`](../../tests/integration/test_older_projects.py).
2. Commit, then `git tag v1.0` and `git push origin v1.0`. [`release.yml`](../../.github/workflows/release.yml) runs the tests, makes the installer and a **draft** of the release on GitHub.
3. Try the installer from the draft on a clean computer, then publish it.

## Before the first release

- [ ] **The models are online.** `put_models.py` makes the files and `models.json`. A release of this repository can have them (`gh release create models-1 D:/models-1/*`), or any other host. Its address goes in `models.json` under `at`. Until then `build.py` refuses. First settle the licences in the [release plan](../../docs/release-plan.md#before-either-is-public).
- [ ] **Signed or not** is decided ([release plan](../../docs/release-plan.md#to-decide-what-is-assumed-until-then)). `build.py --sign "<command> $f"` signs the installer, and the part that removes the app.
- [ ] **It was tried on a clean computer of each kind** (below).
- [ ] The name and the `id`. The icon is a placeholder, drawn by `build.py`.

### What to try on a clean computer

With an NVIDIA card, with an Intel one and with neither; one of them with Smart App Control on.

1. Install it, start it, and check that it names the right card.
2. Pull the network cable in the middle of the download, and plug it in again.
3. Choose a video from another drive, and go to the margins.
4. Close the page. After a minute there is no `pythonw.exe` in the Task Manager any more.
5. Start it without the internet.
6. Move the projects to another drive.
7. Install the next version over it: the projects and the models are still there.
8. Remove it, keep the projects, install it again: they are there.
