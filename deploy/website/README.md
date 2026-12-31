# Website

The interface goes on a static host, and the backend on [Modal](https://modal.com), which charges for a GPU only while it runs. Nothing here is live yet.

`modal_app.py` is the backend's starting point. It runs the `website` edition ([`backend/api/features.py`](../../backend/api/features.py)): uploads only, searches of up to 30 seconds, no developer tools, and everything deleted when it stops.

**Before it can be deployed**
- Add Linux to `uv.lock`. It covers Windows only, so the image does not build.
- Give the pose model (`backend/vision/pose/estimators.py`) an NVIDIA path. It uses DirectML on Windows and the processor everywhere else.
- Put the model weights in the `offside-models` volume, laid out like `models/`.

**Before it can be public**
- One container for each visitor, with a limit on how many and on what each may use. Until then, keep `requires_proxy_auth` and `max_containers=1`: without them anyone could start GPUs on the account.
- A spending limit in Modal's settings.
- Uploading a video in the interface. The backend takes one already, but does not limit its size.
- Check that a job goes on when no request is open. Modal's documentation does not say.

**The interface:** give the backend's address when building it.

```powershell
cd apps/web
$env:VITE_API_URL = 'https://<the backend>'; pnpm build
```

The backend does not accept requests from a page on another address yet (CORS). Either allow the site's address, or have the static host pass `/api` on, which needs no `VITE_API_URL`.
