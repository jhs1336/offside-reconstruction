# Website

The interface and the demos are files on [Cloudflare](https://developers.cloudflare.com/workers/), which are free. The backend runs on [Modal](https://modal.com), which charges for a GPU only while it runs. Between them is a small Worker: it gives each visitor a session, keeps to the limits and passes `/api` on. Nothing here is public until the last command below is given.

| File | What it does |
|---|---|
| `worker/` | The Worker: `door.ts` answers, `ledger.ts` counts, `wrangler.jsonc` has every limit |
| `modal_app.py` | The backend on Modal: its image, GPU and how many at a time |
| `serve.py` | Runs the backend in a container, for one visitor at a time |
| `runs-models.json` | The requests that run a model, which are what is limited |
| `put_models.py` | Puts the models in the Modal volume the backend reads. Which they are is in [`../models.py`](../models.py), for the desktop app too |
| `demos.py` | Makes the demos from exported projects |
| `stand_in.py` | Stands in for Modal on this PC, to try all of it without deploying |
| `measure.py` | Runs incidents from the video to the margins, times them and compares the margins |

The website's part of the interface is in [`apps/web/src/site`](../../apps/web/src/site). The backend is the `website` edition ([`features.py`](../../backend/api/features.py)).

## Trying it on this PC

```powershell
cd deploy/website/worker; pnpm install; cd ../../../apps/web   # pnpm install: the first time
pnpm build --mode website; cd ../..
uv run --no-sync python deploy/website/stand_in.py             # leave it open
cd deploy/website/worker; pnpm dev                             # in another window: http://localhost:8787
```

The models then run on this PC. `stand_in.py --modal` starts real sessions instead, which cost money. The counts are kept between runs, in `worker/.wrangler`: delete that folder to start from nothing. Start `pnpm dev` again after a new build, as it can miss some of the files.

## Putting it online

Needs the Modal and Cloudflare accounts, and the models on this computer (the app downloads or trains them). See [Before it can be public](#before-it-can-be-public) first.

```powershell
$env:PYTHONUTF8 = 1                          # Modal's output has characters the Windows console refuses
modal run deploy/website/put_models.py       # 3.8 GB; once, and after a new model
modal deploy deploy/website/modal_app.py
modal workspace proxy-tokens create --name website   # lets the Worker start sessions; it is shown once

cd apps/web; pnpm build --mode website
cd ../../deploy/website/worker
pnpm wrangler login
pnpm wrangler secret put MODAL_URL           # the address that `modal server info offside/Backend` gives
pnpm wrangler secret put MODAL_TOKEN         # the two halves of the proxy token, joined by a full stop: wk-....ws-...
pnpm wrangler secret put SEAL_KEY            # any long random text
pnpm put-online                              # this makes it public
```

`modal app stop offside` takes the backend away (the models stay in the volume), and `pnpm wrangler delete` the site.

## Demos

Finished incidents that open without a backend. Export them in the app without their video, then:

```powershell
uv run --no-sync python deploy/website/demos.py one.offside.zip two.offside.zip
```

They go by the project's name and are described by its note. The next build puts them on the site. They are not in git.

Add `--may-be-shown` when the footage may be made public. Without it the demos work on this PC, but `pnpm put-online` refuses them. The two that are here now are broadcast footage, to try it with.

## Sessions

- **When one starts:** when a visitor has chosen a file, opens an incident that is not finished, or changes one that is. Looking round, the demos and looking at a finished incident start nothing ([below](#looking-without-a-server)).
- **Whose it is:** each session has a container to itself. The Worker keeps its token in a cookie that only the Worker can read. Modal answers nobody without one, not even the browser's own question whether it may ask (a 401 to the preflight), so pages on another address could not use it directly.
- **When it ends:** after 2 minutes without a request, 15 seconds after the page is closed, or when the visitor's time for the day is used up. While somebody goes through a video, the page keeps it.
- **What is left:** nothing. The container of a session that has ended can be given to the next one, so `serve.py` ends the backend then, deletes what it made and starts another.
- **A container can be lost at any time:** Modal takes GPU machines back now and then, and every request gets a 502. The page then starts a new session and sends the saved incident again. What was made after the last save is made again; the visitor is told.

## Looking without a server

A finished incident that is saved in the browser opens from there, also when the credit or the visitor's time is used up.

- **What is saved for it:** what the backend answers to everything the interface asks (`GET /api/projects/{id}/snapshot`, [`snapshot.py`](../../backend/api/snapshot.py)). It is fetched after each save of a finished incident. It is 0.2 to 1.7 MB: the bodies and the frame are taken from the saved project.
- **It always belongs to the save:** it says which files it was made of, by checksum, and is only kept when the saved project has exactly those.
- **The first change starts a server,** which is sent the incident, and the change is then made. Names, steps and the project's name need none: they are noted in the browser, and the server is told later.
- **When a server ends** and everything is saved, the open incident goes on like this, instead of starting another one.
- **After a change to the backend's code** (any `.py` in `backend/`), what was saved for it before is not used any more, as the answers could be different. Each incident then needs a server once, the next time it is opened.

An incident counts as finished when it has an answer and bodies that are not out of date. Others open on a server, as they have something made at once.

## Limits

All in `worker/wrangler.jsonc`, but for the size and length of a clip (`features.py`).

| Limit | Set to | Notes |
|---|---|---|
| A clip | 30 seconds, 200 MB | Looked at in the browser first, then by the backend |
| New incidents a day | 2 in a browser, 6 from an address | One counts when a model is first run for it. A saved one that is only opened does not |
| Minutes of a GPU a day | 30 in a browser, 60 from an address | Working by hand keeps the GPU as well, so this is what limits the cost |
| Visitors at a time | 4, and 2 from an address | The 4 are also `MOST_VISITORS` in `modal_app.py` |
| A month | $29 of the $30 credit | Counted by the Worker from the seconds used, which is an estimate. **Set the real limit at Modal too** (Settings, Usage and billing) |

An address is counted without being stored as it is, and forgotten the next day.

## Measuring

`measure.py` says at its top how it is used. Do this again after a change of model, of PyTorch or of GPU, and compare the margins with those of the version before.

## Before it can be public

- The licences and terms in the [release plan](../../docs/release-plan.md#before-either-is-public).
- Demos with footage that may be shown.
- A spending limit in Modal's settings.
- The name and the site's address: browsers save by address, so moving later would leave everyone's saved incidents behind.
