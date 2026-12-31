# Website

The interface goes on a static host, and the backend on [Modal](https://modal.com), which charges for a GPU only while it runs. The backend works there, but privately: nothing here is open to visitors yet.

| File | What it does |
|---|---|
| `modal_app.py` | The backend on Modal: its image, GPU and limits |
| `serve.py` | Runs the backend in a container, for one visitor at a time |
| `put_models.py` | Puts the models in the Modal volume the backend reads |
| `measure.py` | Runs incidents from the video to the margins, times them and compares the margins |

It runs the `website` edition ([`backend/api/features.py`](../../backend/api/features.py)): uploads only, searches of up to 30 seconds, no developer tools, and everything deleted when it stops.

## Deploying

Needs the [Modal command line](https://modal.com/docs/guide), signed in, and the models on this computer (the app downloads or trains them).

```powershell
$env:PYTHONUTF8 = 1                          # Modal's output has characters the Windows console refuses
modal run deploy/website/put_models.py       # 3.8 GB; once, and after a new model
modal deploy deploy/website/modal_app.py
modal app stop offside-reconstruction        # takes it down; the models stay in the volume
```

Nothing is charged while there is no session.

## Sessions

- A session is started with this account's token (`modal.Server.from_name("offside-reconstruction", "Backend").sessions.start()`), and gives a token of its own that goes with each request. Without one, Modal answers 401 and no GPU starts.
- Each session has a container to itself. It ends when it is told to, or once nothing has been asked for its `idle_timeout`; a visitor who closes the page costs that much more. A job goes on while nothing is asked, but does not keep the session alive.
- The container of a session that has ended can be given to the next one, with all that is in it. `serve.py` ends the backend then, deletes what it made and starts another.
- **A container can be lost at any time:** Modal takes GPU machines back now and then. Every request then gets a 502, and what was not saved in the browser is gone.

## Measuring

`measure.py` says at its top how it is used. Do this again after a change of model, of PyTorch or of GPU, and compare the margins with those of the version before.

## Before it can be public

- A service that starts sessions for visitors, with a limit on how many and on what each may use. Until then, keep it private and `MOST_VISITORS` low: without limits anyone could start GPUs on the account.
- A spending limit in Modal's settings.
- Uploading a video in the interface. The backend takes one already, but does not limit its size.

**The interface:** give the backend's address when building it.

```powershell
cd apps/web
$env:VITE_API_URL = 'https://<the backend>'; pnpm build
```

The backend does not accept requests from a page on another address yet (CORS). Either allow the site's address, or have the static host pass `/api` on, which needs no `VITE_API_URL`.
