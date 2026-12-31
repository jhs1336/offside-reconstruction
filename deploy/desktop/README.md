# Desktop app

`launch.py` starts the backend and the built interface together, at one address on this computer, and opens the browser:

```powershell
cd apps/web; pnpm build; cd ../..
uv run --no-sync python deploy/desktop/launch.py
```

It runs the `desktop` edition ([`backend/api/features.py`](../../backend/api/features.py)): videos open from where they are, whole matches can be searched, projects are kept, and there are no developer tools. `--port` changes the port, and `--no-browser` only prints the address.

Its projects are in `%LOCALAPPDATA%\offside` (the `id` in [`app-name.json`](../../app-name.json)), apart from the repository's `data/`. It lists the videos in the user's Videos folder. The `OFFSIDE_..._DIR` settings and `OFFSIDE_MEDIA_ROOTS` still change both.

**Still to do**
- An installer that finds out which graphics card there is, downloads the matching packages and the models, and brings FFmpeg.
- Choosing a video anywhere on the computer, not only in the listed folders.
- Refusing requests that come from other web pages.
- Trying it on a clean computer with an NVIDIA card, with an Intel one and with neither, and with Smart App Control on.
