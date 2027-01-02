# Offside Reconstruction

Reconstructs a soccer offside situation in 3D from one ordinary video. At the frame the ball is played, it calibrates the pitch, finds the players, their teams and the ball, builds a 3D body for each player, and measures how far each attacker is from the offside line, with an uncertainty for every margin. Every step can be corrected by hand.

It runs on your own machine: a Python backend (FastAPI) and a web app (React and Three.js).

**What to expect:**

- **An estimate, not a decision.** On the incidents saved so far, a margin's 95% range is mostly ±30-80 cm when an opponent sets the line, and wider when the ball does. A margin inside its range is called *indeterminate*. So is any margin that rests on something nobody has settled, such as which team attacks: the app then says what to settle.
- **No margin has been checked against a measured truth.** The parts are measured one by one, mostly on SoccerNet; the uncertainty of the whole is a model.
- **Broadcast footage works best.** Automatic calibration learned from broadcasts. It failed on all three frames checked from a Veo camera, and such footage is calibrated by hand.

## Required Software

Install these once per machine, on Windows (the only platform the Python lock file covers). All but pnpm are available through winget; the commands are under [Installation](#installation).

| Tool | Version | winget ID | Notes |
| --- | --- | --- | --- |
| Python | 3.11 | `Python.Python.3.11` | 3.12 is allowed too |
| uv | latest | `astral-sh.uv` | Python project + dep manager |
| FFmpeg | latest | `Gyan.FFmpeg` | video I/O |
| Node.js | 26 LTS ("Lithium") | `OpenJS.NodeJS.LTS` | frontend runtime |
| pnpm | latest | n/a | `npm i -g pnpm` (Corepack is unbundled from Node 25+) |

## GPU requirements

The backend supports three compute paths. Pick one per machine at install time:

| Backend | Hardware | Extra flag | Extra prereq |
| --- | --- | --- | --- |
| **XPU** | Intel Arc / Intel integrated GPUs | `--extra xpu` | current Arc driver. oneAPI is not needed: the packages bring what PyTorch uses of it |
| **CUDA 12.8** | NVIDIA GPU, driver supporting CUDA 12.8+ | `--extra cu128` | up-to-date NVIDIA driver |
| **CPU** | anything | `--extra cpu` | none |

Switch at any time by rerunning `uv sync` with a different `--extra`. `torch` / `torchvision` wheels come from the matching PyTorch wheel index (`https://download.pytorch.org/whl/<backend>`).

SAM 3D Body needs the most GPU memory, about 2.9 GB at its peak. The timings in this file are from a laptop's Intel Arc 130V, which shares 16 GB with the rest of the system.

## Installation

### 1. System prerequisites

```powershell
# Python side
winget install --id Python.Python.3.11 -e --source winget
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e

# Frontend side
winget install --id OpenJS.NodeJS.LTS -e
npm install -g pnpm
```

### 2. Backend dependencies (uv)

```powershell
uv sync --extra xpu     # Intel Arc / Intel GPUs
uv sync --extra cu128   # NVIDIA (CUDA 12.8)
uv sync --extra cpu     # CPU only
```

`uv sync` creates `.venv/`, installs everything pinned in `uv.lock`, and routes `torch` / `torchvision` through the backend-specific wheel index.

On Linux (64-bit Intel or AMD) use `cu128` or `cpu`; `xpu` is for Windows only. One of the two is needed there, as it also brings ONNX Runtime, which runs the pose model.

Two optional extras go in the same command: `body3d` for the realistic [3D bodies](#3d-bodies), and `spotter` for the ball-action spotter of [pass detection](#pass-detection):

```powershell
uv sync --extra xpu --extra body3d --extra spotter
```

`uv sync` removes the extras you leave out, so name all of them each time. A bare `uv run` syncs first too, and can replace the GPU build of torch. That is why the commands below use `uv run --no-sync`.

#### pip fallback (skip if using uv)

[`requirements.txt`](./requirements.txt) mirrors the Python deps with minimum version pins. `torch` and `torchvision` need to come from the matching PyTorch wheel index, so install them first with the right `--index-url`, then the rest:

```powershell
# XPU
pip install --index-url https://download.pytorch.org/whl/xpu torch torchvision
pip install -r requirements.txt

# CUDA 12.8
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -r requirements.txt

# CPU
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

### 3. Frontend dependencies (pnpm)

```powershell
cd apps/web
pnpm install
```

`pnpm install` reproduces the exact dependency tree from `pnpm-lock.yaml`.

## Model checkpoints

Weights are read from `models/` at the repo root. Some download by themselves on first use; the project's own are trained with the commands in their sections, on SoccerNet data. Everything still runs without them, with less:

| Model | Path under `models/` | How to get it | Without it |
| --- | --- | --- | --- |
| Pitch markings | `semantic_markings/semantic_markings.pt` | [Train](#learned-semantic-pitch-marking-detection-experimental) (3 h) | Calibration by hand only |
| People and roles | `rf_detr/rf-detr-roles-v2.pth` | [Train](#training-and-benchmarking-the-role-detector) (4 h) | People and the ball, but no roles |
| Ball | `ball/ball-heatmap.pt` | [Train](#ball-detection-and-tracking) (1 h) | The role detector's ball class, which finds fewer |
| Re-identification | `reid/reid-head.npz` | [Train](#player-tracking) (10 min) | Tracks are not refined by appearance |
| RF-DETR (COCO), RTMPose, SynthPose, DINOv2 | `rf_detr/`, `pose/`, `reid/` | By themselves | |
| SAM 3D Body (optional) | Hugging Face's cache | [Request access](#3d-bodies), then by itself | Skeletons (approach B) or simple figures |
| T-DEED spotter (optional) | `spotter/SoccerNetBall_challenge1/checkpoint_best.pt` | [Download](./docs/experiments/pass-detection.md#c-the-ball-action-spotter-spotterpy) | Passes are found from the ball and the players alone |

## Running the backend

The backend is a FastAPI app served by uvicorn. From the repo root:

```powershell
uv run --no-sync fastapi dev backend/api/main.py       # dev server with autoreload on http://127.0.0.1:8000
uv run --no-sync fastapi run backend/api/main.py       # production-style, no reload
```
If blocked by windows services:
```powershell
uv run --no-sync python -m fastapi dev backend/api/main.py
uv run --no-sync python -m fastapi run backend/api/main.py
```

Interactive API docs, with every route, are at `http://127.0.0.1:8000/docs` (Swagger UI) and `/redoc`.

| Environment variable | Default | What it sets |
| --- | --- | --- |
| `OFFSIDE_MEDIA_ROOTS` | `data/` | The folders videos may be opened from, separated by `;` |
| `OFFSIDE_INCIDENTS_DIR` | `data/incidents/` | Where incidents and their results are saved |
| `OFFSIDE_PROJECTS_DIR` | `data/projects/` | Where the project database is |
| `OFFSIDE_CACHE_DIR` | `data/cache/` | Where the [cache](#what-is-saved-and-what-is-cached) is |
| `OFFSIDE_CACHE_GB` | `5` | How large the cache may grow; `0` turns it off |
| `OFFSIDE_VIDEOS_DIR` | `data/videos/` | Where each video's ground settings and pass searches are saved |
| `OFFSIDE_GROUND_POSE` | `rtmpose-l-halpe26` | The [ground positions](#ground-positions)' pose network; `synthpose-b` is the one used before |
| `OFFSIDE_EDITION` | none: everything | What the app offers: `website` or `desktop` ([below](#website-and-desktop-app)) |
| `OFFSIDE_DEV_TOOLS_KEY` | none: off | Turns on the [developer tools](#developer-tools), and opens them. The only one that can also be in a `.env` file |

## Running the frontend

The web app is a Vite + React 19 + TypeScript project with React Three Fiber and drei for 3D, Vitest + Testing Library for tests, and Oxlint for linting. Everything runs from [`apps/web`](./apps/web):

```powershell
cd apps/web
pnpm dev        # Vite dev server with HMR on http://localhost:5173
pnpm build      # TypeScript project build + Vite production bundle into apps/web/dist
pnpm preview    # Serve the built bundle locally
pnpm lint       # Oxlint
```

The app is at <http://localhost:5173/app>: an incident from the video to the answer in six steps (Moment, Pitch, Players, Teams, Bodies, Offside), with the footage and the 3D side by side. Its code is in `apps/web/src/app/`. [`docs/app-contents.md`](./docs/app-contents.md) lists everything there is, whether it is in the app, and the order the app makes it in.

In front of it, at <http://localhost:5173/>, is the website's landing page, which comes in two styles for now: dark there, and light at <http://localhost:5173/light>. Its code is in `apps/web/src/landing/`, and the calls it shows are made by [`landing.py`](./deploy/website/README.md#the-landing-page). Old links into the app (`/#/…`) still lead there. The desktop app has no such page.

The earlier interface is still there for testing: [`docs/workbench.md`](./docs/workbench.md).

**Note**: Run the backend and frontend in two terminals. The dev server forwards `/api` to the backend at `http://127.0.0.1:8000`, set in [`apps/web/vite.config.ts`](./apps/web/vite.config.ts).

## Website and desktop app

Both are this same code. [`backend/api/features.py`](./backend/api/features.py) lists what each one offers; the backend refuses the rest, and the interface asks it (`GET /api/features`) and leaves the rest out. Neither is released yet.

| | From the repository | `website` | `desktop` |
| --- | --- | --- | --- |
| Opens videos from folders | yes | no | yes |
| Chooses any file in Windows' own dialog | on Windows | no | yes |
| Takes uploads | yes | yes: 30 seconds and 200 MB at most | no |
| Keeps projects | yes | in the visitor's browser: the backend deletes them when it stops | yes |
| Longest pass search | whole match | 30 seconds | whole match |
| Ball-action spotter | if installed | yes | yes |
| Labelling and developer tools | yes | no | no |
| Moves its folder, and ends with its last page | no | no | yes |

What only one of them needs is in [`deploy/website`](./deploy/website/README.md) (the backend on Modal, and what is in front of it) and [`deploy/desktop`](./deploy/desktop/README.md) (the installer, the first start and the launcher).

When the interface and the backend are at different addresses, set `VITE_API_URL` to the backend's while building the interface. The website does not need it: its host passes `/api` on.

The app's name is in [`app-name.json`](./app-name.json) and nowhere else in the code.

## Using the app

Under **New incident**, choose a video from the list, which has those in `data/` and in the folders of `OFFSIDE_MEDIA_ROOTS`, or press **Choose a file** for any other on this computer (on Windows). Then go to the frame where the ball is played (or let **Find passes** look for it) and press **Use this frame**. Then check each step:

| Step | What the app works out | What you can correct |
| --- | --- | --- |
| **Moment** | Whether the ball is touched at this frame, or at one close by | The frame |
| **Pitch** | The calibration, and one verdict on it | Lines, corners, which end, the pitch's size |
| **Players** | Everyone's role and place, and the ball | Roles, places, missed people, the ball and its height |
| **Teams** | The two kits, who attacks and which way | Teams, direction, who plays what part, defenders out of view |
| **Bodies** | A 3D body for everyone, checked against the footage | The method, and how many frames it uses |
| **Offside** | The line, every attacker's margin and its uncertainty | The line and what it rests on, under **Correct by hand** |

The rest runs by itself, in the order the parts depend on each other: the camera, the players and the ball are followed through the frames around, which tells who is in the air and how high the ball is. The bar at the bottom left shows what is running and whether to wait for it. When something changes, only what rests on it is made again. A finished incident is never changed by itself. `GET /api/incidents/{id}/pipeline` gives each part's state (`done`, `missing`, `outdated`, `improvable` or `failed`) and why.

**To keep a project, or open it on another computer:** the arrow beside its time, at the top left, exports it as one file, with or without its video. **Import project**, in the list of incidents, opens such a file. **Rename** and **Delete project** are under the same arrow, and on each incident in the list. A deleted project can be put back from **Recently deleted**, at the end of the list, until it is deleted there for good.

**Earlier answers**, in the Offside step, sets the answer beside those it had before, with what was changed in between. **Go back to this** sets every correction as it was for that answer: the attack, the roles, the places, the line, the teams, who is a referee, and the pitch. The answer that is left stays in the list. **What has run**, there and in the Bodies step, lists every job, how long it took and why one failed.

**Your decision**, in the Offside step, is for the user's own conclusion about an attacker: offside, onside or too close, and why. When the answer changes afterwards, the app says so. **Save report** makes one page of it (PDF): the decision, the margin, the footage with the line on it, the 3D as it is shown, and what was corrected by hand.

**Model versions**, in the Bodies and Offside steps, says for each part whether the model that made it is still the one in use. **Make them again** redoes what an older one made and what rests on it, with the corrections kept. In the list of incidents, **Older models** shows only those that have such a part. After training a model again, restart the backend. For results from before 2026-12-25 it is not known which version found the painted lines and the ball, or told players apart while following them.

**Not in the app yet:** uploading a video through the browser.

### Videos and incidents

Every frame is addressed by its own timestamp (PTS), so videos with a variable frame rate are safe. An incident is a folder, `data/incidents/<id>/`, with the chosen frame (`frame.png`), `incident.json` and one file per result.

| Endpoint | What it does |
| --- | --- |
| `GET /api/videos` | The video files in the allowed folders |
| `POST /api/videos` | Open one: `{"source": {"kind": "local_path", "path": ...}}`; its frames' timestamps are then measured in the background |
| `GET /api/videos/{video_id}/frames`, `.../frames/{pts}/image` | Every frame's timestamp; one frame's picture |
| `POST /api/incidents` | Save an incident: `{"video_id": ..., "pts": ...}` |
| `GET /api/incidents`, `GET /api/incidents/{id}` | All incidents; one incident |
| `POST /api/incidents/{id}/open` | Open the incident's video again, which tracking needs |

### Projects and jobs

A project is one video and the one moment of it that is analysed. Its routes go from a video to an offside margin in order; the moment is an incident, so every route under `/api/incidents/{id}` works on it too, to correct any part by hand.

| Endpoint | What it does |
| --- | --- |
| `POST /api/projects` | Make a project: `{"name": ...}`, or `{"incident_id": ...}` for an incident that has none |
| `GET /api/projects` | Every project, the newest first |
| `GET /api/projects/{id}` | The project: its video, its moment, the state of each part and its jobs |
| `DELETE /api/projects/{id}` | Delete it. Its moment, with everything made for it, goes to `data/incidents/.trash/`, from where it can be put back. Its video stays, an uploaded one too |
| `POST /api/projects/{id}/video` | A form with `path` (a video in an allowed folder, read where it is) or `file` (an upload, kept in `uploads/` in the first allowed folder). Its frames are then timed in the background: ready when `video.status` is |
| `GET /api/projects/{id}/frames` | Every frame's timestamp, and where to get its picture |
| `PUT /api/projects/{id}/moment` | Choose the frame the ball is played at: `{"pts": ...}`. Another frame starts afresh |
| `POST /api/projects/{id}/calibration` | **Job.** Fit and save the pitch: `{"points": [...], "lines": [...]}`, or `{"method": "automatic", "points": []}` |
| `POST /api/projects/{id}/detection` | **Job.** Find the people and the ball |
| `POST /api/projects/{id}/tracking` | **Job.** Follow the camera, the players and the ball through the seconds around, and work out where everyone ran: who is in the air, and how high the ball is. Makes what is missing or out of date; `{"parts": ["camera", "tracks", "places", "ball"], "before_s": 4, "after_s": 4}` makes the parts named |
| `POST /api/projects/{id}/preview` | **Job.** Quick bodies from the chosen frame alone, for no verdict. The app does not use them. Refused where there are bodies already, without a GPU, and before the body model was ever downloaded. `DELETE` stops or removes it |
| `POST /api/projects/{id}/preparation` | **Job.** Do the first rebuild's work ahead, without saving any bodies: the rebuild then takes seconds. Can run beside following the ball; any other job that needs a model stops it. Refused as the quick bodies are, and when the cache is off |
| `POST /api/projects/{id}/reconstruction` | **Job.** Rebuild the people in 3D, and first whatever that rests on in the frame: `{"approach": "hybrid", "people": "all", "frames": 0}`. Best after the tracking, and refused while it runs |
| `GET /api/projects/{id}/analysis` | The offside line and every attacker's margin, from what is saved now |
| `GET /api/projects/{id}/scene` | The 3D scene, with the offside line and the margins too |
| `POST /api/projects/{id}/refresh` | **Job.** Make again what a model made that has been replaced since, and what rests on it |
| `PATCH /api/projects/{id}` | Rename it: `{"name": ...}`; `null` goes back to its video and time |
| `GET /api/projects/deleted` | Those in the trash. `POST .../deleted/{entry}/restore` puts one back, `DELETE .../deleted/{entry}` deletes it for good |
| `GET /api/projects/{id}/export` | All of it as one file; `?video=true` puts its video in too |
| `GET /api/projects/{id}/snapshot` | The answers to everything the interface asks of a finished incident, as one file: what the website saves to show it without a backend (409: not finished) |
| `PUT /api/uploads/{id}?offset=N` | Send a file in parts, under an ID you make up. `POST /api/uploads/{id}/video` then opens it as a video, and the next line takes it as a project |
| `POST /api/projects/import` | A form with `file`, or the ID of an `upload`: bring one in. One that is here already comes in beside it, as a copy |
| `GET /api/jobs` | The jobs that have run, the newest first, also from before a restart; `?incident_id=` for one incident's, `&active=true` for those that still run or wait |
| `GET /api/jobs/{id}` | How far a job is: `queued`, `running` (with its `stage`, and its `progress` in it when it can say), `done`, `failed` (with its `error`) or `cancelled` |
| `POST /api/jobs/{id}/cancel` | Stop a job: at once while it is queued, else before its next stage, between two frames while it follows the video, and between two passes of the body model. What its earlier stages saved stays |

What runs a model answers `202` with a job at once. Two threads of the backend run them, each in the order they were asked for ([`jobs.py`](./backend/api/jobs.py)): one for tracking, which takes minutes, and one for everything else, which so never waits for it. What ran, how long each stage took and why one failed are kept in the project database, for the newest 200 of each incident. One that a restart cut off says so; what its finished stages saved stays. A step asked for too early answers `409` and says what comes first.

The app finds the people, follows the play and rebuilds the bodies through these jobs. The search for a pass (`/api/videos/{video_id}/pass-scans`) has its own, which can be stopped and resumed. The automatic pitch preview and the ground positions of one frame are still answered directly, when the model is done.

### What is saved, and what is cached

Two kinds of storage are kept apart: what a project **is**, which must not be lost, and what only saves **time**, which can be deleted whenever you like.

| What | Where |
| --- | --- |
| Projects: name, video, chosen moment | `data/projects/projects.db` (SQLite, [`database.py`](./backend/api/database.py)) |
| What opening each video found: codec, size, the time of every frame | the same database, so a video opened before is ready at once |
| The last offside analysis of each incident, and the 100 newest answers it has had, with what was changed before each and what was set by hand for it | the same database ([`answer_history.py`](./backend/api/answer_history.py)) |
| The jobs that have run | the same database ([`job_history.py`](./backend/api/job_history.py)) |
| The names given to players and teams, and how far the user has been through the steps | `workspace.json`, in the incident's folder ([`workspace.py`](./backend/api/workspace.py)) |
| What the user decided, and the answer they decided on | `verdict.json`, in the incident's folder ([`verdict.py`](./backend/api/verdict.py)) |
| The chosen frame, pitch, detections, teams, tracks, poses, bodies and their meshes, and every correction made by hand | ordinary files in `data/incidents/{id}/` ([`incident_store.py`](./backend/api/incident_store.py)) |
| Ground settings and pass searches of a video | `data/videos/{video_id}/` |
| The videos | where they are; uploads in `data/uploads/` |
| The cache: what every model found, and the 3D scenes | `data/cache/cache.db` ([`stage_cache.py`](./backend/api/stage_cache.py)) |

An answer is added to an incident's earlier ones when it says something else than the last: another line, margin or verdict to the millimetre, or other corrections. Several goes at the same correction within a minute count as one, and an answer measured where people stand only because the bodies are missing or out of date is not added. Names and earlier answers follow each person when everyone is looked for again.

**One file.** An exported project is a zip with everything above but the cache, and the video if asked for ([`project_archive.py`](./backend/api/project_archive.py)). Importing checks every record in it and changes nothing when one is damaged. A video that is not in the file is looked for in the allowed folders by its content, whatever it is called, now and whenever the project is opened; so is one that was moved or renamed.

Projects saved as `project.json` files by earlier versions are brought into the database the first time it is made. The files are left where they are and no longer read.

**How the cache knows what is out of date.** It is never told. Each result is kept under a hash of everything it was made from: the picture's pixels, the boxes, the settings, which weights, and the code that does it. A changed input gives another hash, so only what rests on it is worked out again; an input changed back finds the old result.

| Stage | Kept for each | Worked out again when |
| --- | --- | --- |
| `people` | frame | the detector changes |
| `ball` | frame | the detector changes |
| `keypoints`, `landmarks` | frame's boxes | the boxes or the network change |
| `looks` (who is who, for tracking) | frame's boxes | the boxes or the network change |
| `lines` (painted lines) | frame | the line colours or the network change |
| `motion` (of the camera) | stretch of video | another stretch is followed; not when the pitch is corrected |
| `body` | person | their box, mask or landmarks change, or the camera's view of the pitch |
| `fit` (a body on the pitch) | person | their body, their role, where they stand or the camera changes |
| `skeletons` | whole frame | anything the geometric method, or bodies over neighbouring frames, use changes |
| `scene` | incident | any of its saved files changes |

So what a change costs, on an incident with 11 people (Arc 130V, 720p):

| Change | What runs | Time |
| --- | --- | --- |
| The offside line, a team, the ball, a player's part in the attack | no model: only the scene | 0.2 s |
| A player's role | the fit of that one player | 32 s right after a restart, most of it loading the body model |
| The pitch | the bodies and their fits, as the camera sees them differently. Nobody is looked for again: where they stand takes 0.04 s, following the camera again (1 s either side) 1.7 s instead of 8 s | 48 s |
| Nothing: the backend was restarted and the project opened again | nothing | 0.03 s for the video, 0.02 s for the scene |
| Nothing: the bodies are rebuilt all the same | nothing | 2 s instead of 60 s |

Following the play again (after a cut was found, or a stopped job) looks only at frames not seen before. Making a pitch or the detections again with the same result keeps their time, so that nothing made from them counts as out of date.

`GET /api/cache` says what each stage keeps and how often it was of use; `DELETE /api/cache` empties it (`?stage=fit` for one stage). When it is full, what was used longest ago goes. Replaced a model's weights? Restart the backend: until then the old network is still the one in memory. Decoded pictures are kept in memory only: reading one takes 3 to 5 ms, and an incident's would take about a gigabyte of disk.

## Automatic pitch-marking detection (classical, experimental)

[`backend/vision/calibration/marking_detection`](./backend/vision/calibration/marking_detection) finds candidate pitch-line segments and their junctions (typed L/T/X) in a still frame using classical image processing only. On its own it does **not** say which pitch line a segment is; the [automatic calibration](#automatic-pitch-calibration-hybrid) below combines it with the semantic network, and that is what the app uses. The comparison of techniques behind it is in [`docs/experiments/classical-pitch-marking-detection.md`](./docs/experiments/classical-pitch-marking-detection.md).

```powershell
# Draw detected segments/junctions over images (writes <name>.markings.png beside each image)
uv run --no-sync python -m backend.vision.calibration.marking_detection data/incidents/<id>/frame.png
# Into a folder, also saving the intermediate masks and the detection as JSON
uv run --no-sync python -m backend.vision.calibration.marking_detection <images>... --out <dir> --stages --json
```

### Benchmark against SoccerNet camera-calibration annotations

Expects the SoccerNet calibration frames (`NNNNN.jpg` + `NNNNN.json` + `match_info.json`) in `data/samples/camera-callibration-frames/train` (override with `--data`). Frames are split per match into `dev` (tuning) and `test` (held out, about 20% of matches).

```powershell
uv run --no-sync python -m backend.vision.evaluation markings --split dev --per-match 1
uv run --no-sync python -m backend.vision.evaluation markings --split test --per-match 2 --report report.json
```

## Learned semantic pitch-marking detection (experimental)

[`backend/vision/calibration/semantic_markings`](./backend/vision/calibration/semantic_markings) is a neural network, trained on the SoccerNet calibration annotations, that says *which* marking it sees in pitch-template terms. It names each line (touchlines, goal lines, halfway line, each edge of the penalty and goal areas, centre circle, penalty arcs, goal posts and crossbars) and each landmark by its template ID, so detections match the template directly. The app uses it through the [automatic calibration](#automatic-pitch-calibration-hybrid) below, not on its own. Training, design comparisons and results are in [`docs/experiments/learned-semantic-pitch-markings.md`](./docs/experiments/learned-semantic-pitch-markings.md).

Train the weights into `models/semantic_markings/semantic_markings.pt`, the path every command below reads by default. Training wants a GPU: a 12-epoch ResNet-34 run took just under 3 hours on an Intel Arc 130V (`uv sync --extra xpu`). Inference runs on the CPU at about 0.25 s per frame. The device is picked automatically (CUDA, then XPU, then CPU) or set with `--device`. `predict --fit --lines` also uses crossings of detected lines when fitting.

```powershell
# Train on the SoccerNet calibration frames (same folder as the benchmark above); --resume continues a stopped run
uv run --no-sync python -m backend.vision.calibration.semantic_markings train --backbone resnet34 --epochs 12
# Detect in images: writes <name>.semantic.png (and .semantic.json); --fit also fits the
# homography with the calibration solver and draws the projected template
uv run --no-sync python -m backend.vision.calibration.semantic_markings predict data/incidents/<id>/frame.png --fit --json
# Benchmark on the held-out test matches (all frames; --per-match N to sample)
uv run --no-sync python -m backend.vision.evaluation semantic --split test --report report.json
```

## Automatic pitch calibration (hybrid)

[`backend/vision/calibration/hybrid_calibration`](./backend/vision/calibration/hybrid_calibration) calibrates a frame automatically by combining the two detectors above: the classical detector finds the painted lines to sub-pixel precision, and the semantic network names each line pixel. The named pixels are fitted to the pitch template as a homography plus lens distortion and pitch size. The result is rated `high`, `medium` or `low` confidence from checks the fit can make on itself, with the reasons as warnings. Each result comes with the template drawn through the calibration, and functions that map between image pixels and pitch metres including the lens.

The fit can be corrected by saying where a landmark, or the visible stretch of a straight painted line, really is: the frame is refitted through it, and the drawn lines are saved with the calibration (`lines`). The two ends of the pitch can be swapped; other incidents from the same video, once saved, choose the end automatically. Saving stores the calibration, its lens coefficient, its [camera](#camera-model) and its [validation](#calibration-validation) in the incident's `calibration.json` (schema version 4; versions 1 to 3 are still read, without what they lack).

It needs the semantic weights above (`models/semantic_markings/semantic_markings.pt`). Without them the pitch is calibrated by hand, and the app says why.

The app asks the backend to load the model in the background when it opens; that takes about 10 s on a laptop. After that a 1280×720 frame takes about 1–1.5 s, and a refit after a correction 0.3–1.2 s.

| Route | Purpose |
| --- | --- |
| `GET /api/calibration/automatic` | Whether automatic calibration can run here |
| `POST /api/calibration/automatic/warm-up` | Start loading the model in the background |
| `POST /api/incidents/{id}/calibration/automatic` | Calibrate the stored frame, through `points` and `lines` (the user's corrections) if given, turned end for end with `"swap_ends": true`; nothing is saved |
| `PUT /api/incidents/{id}/calibration` | Save, with `"method": "automatic"` (and `swap_ends`) or the default `"manual_correspondences"` |

Design, tuning, results and the correction method are in [`docs/experiments/hybrid-pitch-calibration.md`](./docs/experiments/hybrid-pitch-calibration.md).

When the incident frame's own fit is rated low or fails and the incident has a [camera track](./docs/experiments/camera-tracking.md), it takes its calibration from the track, whose camera is fitted to the painted lines of the whole shot. On SoccerNet GSR's held-out clips this took such frames from 61% to 87% within 10 px (worst marking), and every one got a calibration. See [`docs/experiments/shot-lines.md`](./docs/experiments/shot-lines.md). With your own corrections the frame is instead [fitted again starting from the track](./docs/experiments/track-start.md).

After any other automatic calibration the app compares it with where the frames around it alone put the pitch, and asks you to check the drawn lines when some marking is more than 10 px apart. That is a hint, not a safety net: see [`docs/experiments/second-opinion.md`](./docs/experiments/second-opinion.md).

Automatic calibration does not work on Veo-style footage yet. [`docs/veo-calibration-options.md`](./docs/veo-calibration-options.md) lists datasets and alternatives.

```powershell
# Calibrate frames: writes <name>.hybrid.png (template over the frame, goal frames through the camera, the confidence) and, with --json, the full result
uv run --no-sync python -m backend.vision.calibration.hybrid_calibration data/incidents/<id>/frame.png --json --out <dir>
# Known pitch size: give it, and keep it fixed instead of measuring it from the frame
uv run --no-sync python -m backend.vision.calibration.hybrid_calibration <images>... --length 100 --width 64 --fixed-size
# Benchmark on the held-out test matches, against the network alone and a fit to the annotations themselves,
# with the camera scored in 3D on the goal frames (add --geometric to also use the geometric line matcher)
uv run --no-sync python -m backend.vision.evaluation hybrid --split test --report report.json
```

### Camera model

[`backend/vision/calibration/camera_model`](./backend/vision/calibration/camera_model) recovers the camera behind a calibration, `p ~ K [R | t] P`, so points above the ground (a player's head, the crossbar) can be projected too:

- **From the calibration:** focal length, position, rotation (as pan, tilt and roll), lens and pitch size.
- **From the frame:** the ground markings, the goal posts and crossbars the network finds, and any clicked landmarks, including the goal frames' top corners.
- **Assumed:** square pixels, no skew and a centred principal point.

The fit reports one-sigma uncertainties, whether the frame measured the focal length or a typical broadcast value was assumed (one planar view cannot always tell), and how precisely a player-sized vertical is placed. It is rated good, usable or poor.

Every automatic and manual calibration in the app now has a camera, stored in `calibration.json`. `camera_model.models.camera_of(record.camera)` rebuilds it for projecting world points (`project`) or casting image points onto a horizontal plane (`to_plane`). Results are in [`docs/experiments/camera-model.md`](./docs/experiments/camera-model.md).

### Correspondence matching

[`backend/vision/calibration/correspondence`](./backend/vision/calibration/correspondence) decides which image line is which pitch line from geometry, without the network's names. It uses:

- **parallelism:** vanishing-point families;
- **known dimensions:** spacing ratios, in 1D coordinates that are affine in pitch position;
- **relative line lengths and intersections;**
- **symmetry;**
- **goal locations;**
- **previously identified landmarks:** clicks, and the camera position from other frames.

It also turns a calibration end for end, and chooses the end from other frames of the same camera. On SoccerNet the network's names were better wherever both worked. So the matcher runs while the user is correcting a calibration, and otherwise only on request (`HybridSettings`, or `--geometric` in the benchmark). Results are in [`docs/experiments/correspondence-matching.md`](./docs/experiments/correspondence-matching.md).

### Pitch size, line colours and football fields

These belong to the ground, so every incident of a video shares them:

- **Pitch size.** A manual calibration measures the length and width where its points and lines pin them down, and an automatic one starts from 105 × 68 m. A size you enter is held fixed. When the length is not known, the results that depend on it say so.
- **Line colours.** On a ground with several sports' lines, pick the soccer lines' colours from the frame, and only those are used. Not yet measured on a real ground of this kind.
- **American and Canadian football fields.** Calibrate by hand: the football lines can be used beside the soccer ones. Automatic calibration does not run on these fields.

| Endpoint | What it does |
| --- | --- |
| `GET`/`PUT /api/videos/{video_id}/field-settings` | Read or change them: `pitch_length`, `pitch_width`, `line_colours`, `football` |
| `POST /api/incidents/{id}/line-colours/sample` | The line colour at a clicked pixel |
| `GET /api/incidents/{id}/line-colours/preview.jpg` | The frame as the line detectors would see it |

## Calibration validation

[`backend/vision/calibration/validation`](./backend/vision/calibration/validation) checks every calibration, automatic or manual, against what the detectors found in its frame:

- **Landmarks:** the network's landmarks and the user's points against where the calibration puts them.
- **Named lines:** line points the network names as a marking against that marking.
- **All paint:** every detected line point against the nearest predicted line, which needs no network. This includes how much of the predicted paint is really there.
- **Uncertainty:** the automatic fit's own uncertainty.

Each check reports reprojection errors (n, RMS, median, p90, max).

Saving writes the validation into `calibration.json` and a debug image, `calibration_debug.png`, beside it.

An automatic calibration without corrections is **accepted automatically** only when a rule chosen by experiment passes it. The rule was chosen on SoccerNet frames the network never trained on, then tested on held-out matches; see the write-up. Otherwise the user is asked to review it.

With the user's own points the checks are advice. Manual fits are validated against the frame's lines too, by the classical detector alone if the model is not installed, so manual calibration works and is checked even when automatic detection fails. The experiment, its thresholds and their measured reliability are in [`docs/experiments/calibration-validation.md`](./docs/experiments/calibration-validation.md).

| Endpoint | Purpose |
| --- | --- |
| `POST /api/incidents/{id}/calibration/solve` | Manual fit of the stored frame, with its camera and validation; nothing is saved |
| `GET /api/incidents/{id}/calibration/debug.png` | The saved calibration's debug image |

The automatic endpoint and `PUT /api/incidents/{id}/calibration` now return a `validation` as well.

```powershell
# Calibrate (automatically, or from clicks with --points/--manual), validate, and write the debug image;
# prints the mapping, the camera, field coordinates of --at U,V points, the decision and the reprojection errors
uv run --no-sync python -m backend.vision.calibration.validation data/incidents/<id>/frame.png --out <dir>

# The acceptance experiment: benchmark both splits, choose the rule on val, test it once
uv run --no-sync python -m backend.vision.evaluation hybrid --split val --report data/reports/validation-val.json
uv run --no-sync python -m backend.vision.evaluation acceptance data/reports/validation-val.json --held-out data/reports/validation-test.json
```

## Camera tracking

[`backend/vision/calibration/camera_tracking`](./backend/vision/calibration/camera_tracking) gives every frame of the shot around an incident its own camera while the broadcast camera pans, tilts and zooms. Well-spread frames are calibrated on their own, the incident's saved calibration among them, and one fixed camera position is fitted to them together with the picture's motion between frames. It finds cuts and logo wipes, and never carries the camera across one.

On a held-out broadcast clip the pitch lands a median 5.9 px (at 960 px wide) from independent calibrations, against 127 px when the incident's camera is held still. It fails in shots without readable markings, such as close-ups and replays, and it assumes a camera that turns and zooms but does not move.

| Endpoint | What it does |
| --- | --- |
| `POST /api/incidents/{id}/camera-track` | Start: `{"video_id": ..., "before_s": 4, "after_s": 4}`. With `"use_saved": false` it rests on the frames around the incident alone |
| `GET /api/incidents/{id}/camera-track` | Progress, then the saved track (`camera_track.json`) |

```powershell
# Follow the camera around a frame; --render draws the pitch through every frame's camera
uv run --no-sync python -m backend.vision.calibration.camera_tracking data/samples/smoke/leicester_60s.mkv --frame 435 --render --out <dir>
```

The method and the measurements are in [`docs/experiments/camera-tracking.md`](./docs/experiments/camera-tracking.md).

## Player detection

[`backend/vision/detection`](./backend/vision/detection) finds the people and the ball in an incident's frame with [RF-DETR](https://github.com/roboflow/rf-detr) (Apache-2.0, `rfdetr` package). Each detection has:

- **Box:** in the frame's original pixels, origin at the top-left corner, as for annotations and calibration clicks.
- **Score:** the model's score for the class (not a calibrated probability).
- **Class:** `player`, `goalkeeper`, `referee`, `other_person`, `person` (a person whose role the model cannot tell) or `ball`. The model's score for every other class is kept too.
- **Mask (optional):** COCO run-length encoding over the whole frame.

Whatever resizing a model does internally is undone first.

**Models**, the first one installed being used:

- **Retrained role detector** (`rf-detr-roles-v2.pth`). RF-DETR Medium fine-tuned on six matches of SoccerNet Game State Reconstruction, with every kit randomly recoloured in most training frames. Absolute kit colour stops being a cue, so the network has to tell a referee from a player by who else wears the same kit.
- **First role detector** (`rf-detr-roles.pth`). The same network fine-tuned on three matches. It tells roles apart too, but labels by kit colour, so a referee in white can come out as a player.
- **COCO-pretrained RF-DETR Medium** (the fallback). It finds people and the ball but not roles, and says so with every result.

Masks come from RF-DETR's COCO segmentation model, matched to each box.

RF-DETR's own COCO weights download into `models/rf_detr/` on first use. Each detection is shown in the app at a per-class threshold that was measured on the validation split.

**After the network:**

- **One detection per person.** Two network queries for the same person (often a goalkeeper as both "player" and "goalkeeper") are merged. The merged detection keeps both roles' scores. The boxes merged into it are kept too, as now and then one is another player ([Missed players](./docs/experiments/missed-players.md)).
- **Kit check of roles** (on for the first role detector; its record's `kit_check` says so). Roles are checked against the kit colours of everyone in the frame:
  - **Team kit:** four or more people in one kit cannot be officials.
  - **Odd kit:** when both teams are in view and the network sees no referee, a "player" whose kit matches neither team becomes a referee or a goalkeeper. If the incident has a calibration of the frame, someone standing in a penalty area is a goalkeeper and anyone else a referee.
  - **Keeper position** (with a calibration): a "goalkeeper" in an odd kit far from both penalty areas is a referee.

  Each changed detection keeps the network's class and the rule that changed it. The check gives the retrained detector no gain, so it is off for it.

**Measured** on SoccerNet GSR's three test matches, which the retrained detector never saw. Errors that break an offside decision are an official shown as a player, a player shown as an official, or someone shown twice.

| Frames with such an error | |
| --- | --- |
| First detector as it was | 29.9% |
| First detector with the kit check and a calibration | 13.1% |
| **Retrained detector** | **4.6%** |

With the retrained detector, referees came out as players 9 times and as goalkeepers 0 times, against 229 and 76 before. Most of what is left is duplicates.

**Correcting a role.** Anyone can be made a player, goalkeeper, referee or other person, also someone found only with a low score. The correction is saved in `detections.json` (`source: "corrected"`, with the automatic role in `automatic_class`). It is kept when you detect again, on the new detection whose box overlaps the old one.

Detection runs on the stored frame and is saved beside it as `detections.json`, with a debug image, `detections_debug.png`.

The model loads in the background (about 15 s). After that, a 1280×720 frame takes about 1 s on an Intel Arc 130V, including both networks, the masks and the debug image.

| Route | Purpose |
| --- | --- |
| `GET /api/detection` | Whether detection can run, and whether it identifies roles |
| `POST /api/detection/warm-up` | Start loading the model in the background |
| `POST /api/incidents/{id}/detection` | Detect in the stored frame and save the result |
| `GET /api/incidents/{id}/detection` | The saved detections |
| `GET /api/incidents/{id}/detection/debug.png` | The saved detections drawn over the frame |
| `POST /api/incidents/{id}/detection/by-hand` | Go on when the detector cannot run: nobody is found, and everyone is added by hand. Never replaces what was found |
| `PUT /api/incidents/{id}/detection/detections/{detection_id}/role` | Set a person's role by hand: `{"class_name": "referee"}` |
| `DELETE /api/incidents/{id}/detection/detections/{detection_id}/role` | Back to the automatic role |

```powershell
# Detect in images: writes <name>.detections.png (and .detections.json) — role detector if installed, else COCO
uv run --no-sync python -m backend.vision.detection data/incidents/<id>/frame.png --json --out <dir>
uv run --no-sync python -m backend.vision.detection <images>... --pretrained   # force the COCO model
```

### Training and benchmarking the role detector

**Dataset.** Download and unzip [SoccerNet GSR 2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) (GPL-3.0; about 30 GB for `train`, `valid` and `test`) into `data/samples/soccernet-gsr/<split>/`.

**Training.** RF-DETR's own trainer needs PyTorch Lightning, which has no Intel XPU support, so `train` is a plain PyTorch loop around RF-DETR's network and loss. It writes the weights (`--out`) and a record of the settings beside them.

The retrained detector used:
- `--recolour 0.6`: kit recolouring in 60% of frames;
- `--extra-split valid`: training on `train` and `valid`, holding out every 4th `valid` clip for choosing the epoch and thresholds.

Five epochs took about 4 hours on an Arc 130V.

**Benchmark.** Choose thresholds on `valid`, then score `test` once with them. `evaluation detection` saves the raw network output; `evaluation roles` applies duplicate merging and the kit check to such a report and scores it match by match (GSR has only three matches per split, and role errors depend on the match).

```powershell
# Retrained role detector
uv run --no-sync python -m backend.vision.detection.train --epochs 5 --step 15 --batch 2 --accumulate 4 --recolour 0.6 --extra-split valid --holdout-every 4 --out models/rf_detr/rf-detr-roles-v2.pth
uv run --no-sync python -m backend.vision.evaluation detection --split valid --variant RFDETRMedium --weights models/rf_detr/rf-detr-roles-v2.pth --shape 544 960 --report data/reports/detection-roles-v2-valid.json
uv run --no-sync python -m backend.vision.evaluation detection --split test --variant RFDETRMedium --weights models/rf_detr/rf-detr-roles-v2.pth --shape 544 960 --report data/reports/detection-roles-v2-test.json
# Thresholds on the held-out valid clips (stored in the record, with kit_check off), then test per match
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-v2-valid.json --held-out-clips models/rf_detr/rf-detr-roles-v2.json --no-kit-check --out data/reports/detection-v2-merge-heldout.json
uv run --no-sync python -m backend.vision.detection.train --thresholds data/reports/detection-v2-merge-heldout.json --out models/rf_detr/rf-detr-roles-v2.pth
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-v2-test.json --no-kit-check --thresholds-from data/reports/detection-v2-merge-heldout.json
```

The first role detector's commands (training on `train` only, the kit check, `--positions` for GSR's pitch positions in place of a calibration) are in the experiment doc.

Design, results and known failures are in [`docs/experiments/player-detection.md`](./docs/experiments/player-detection.md).

**Missed players.** The app suggests players who seem to have no label: those a second look at the incident frame, in four larger parts, shows and the first did not, and those the frames before and after show and this one does not. The user adds them or says that nobody is there, and an offside position they would change waits for that. A player the detector found and took for whoever they stand behind comes back without asking when the frames around show both of them ([`put_back.py`](./backend/api/put_back.py)), and is rebuilt in 3D from what is seen of them and from frames in which they are in the clear ([`hidden.py`](./backend/vision/reconstruction/hybrid/hidden.py), [`docs/experiments/hidden-players.md`](./docs/experiments/hidden-players.md); `evaluation hidden-bodies` measures it). Nobody else is looked at twice. What each step gains is in [`docs/experiments/missed-players.md`](./docs/experiments/missed-players.md); `evaluation missed-people [--closer]` measures it.

## Player tracking

[`backend/vision/tracking`](./backend/vision/tracking) follows every person through the frames around an incident. Detection finds the people in one frame; tracking decides which detections in successive frames are the same person, and gives each person one ID for as long as they can be followed. The ball is tracked separately ([Ball detection and tracking](#ball-detection-and-tracking)).

Each frame, the tracker:

- predicts every track's next position (a Kalman filter), corrected for the camera's pan and zoom since the last frame;
- compares the new detections with those predictions, and associates them;
- gives a new ID to an unmatched confident detection;
- updates each matched track;
- retires a track that has been lost for too long.

Every **observation** is stored with:

- the track ID;
- the frame's timestamp (video frame index, PTS and seconds);
- the detection itself (box in source pixels, role, scores).

Each track also has a role, by score-weighted vote over its observations.

Two trackers are implemented and compared on SoccerNet GSR, frame by frame against its annotated identities:

- **BoT-SORT**, the default: on three unseen matches, HOTA 69.2, IDF1 83.9 and 902 identity switches;
- **ByteTrack:** HOTA 67.3, IDF1 80.8 and 1314 identity switches.

BoT-SORT's advantage is its compensation for camera motion.

**Second pass.** The app then refines the finished tracks by appearance, with a re-identification head trained on GSR identities: it joins the pieces of one person, and cuts a track where its looks change at an overlap. On the same matches this gives HOTA 70.8, IDF1 86.7 and 848 identity switches. Most errors left are frames where one box covers two players.

Tracking runs in the background, about a minute on an Arc 130V, and is saved beside the incident as `player_tracks.json`. When the incident has a camera track, its shot cuts restart the IDs.

A detection can be put on another track, a new one or none, for that frame or from that frame on. Teams and ground positions follow, and corrections are kept when you track again.

| Endpoint | Purpose |
|---|---|
| `POST /api/incidents/{id}/player-tracks` | Start tracking: `{"video_id": ..., "before_s": 4, "after_s": 4, "tracker": "botsort"}` |
| `GET /api/incidents/{id}/player-tracks` | Progress, then the saved tracks |
| `GET /api/incidents/{id}/player-tracks/record` | The saved tracks: every observation and track summary |
| `GET /api/incidents/{id}/player-tracks/frames/{frame_index}` | One frame's tracked people, with their tracks |
| `POST`/`DELETE /api/incidents/{id}/player-tracks/corrections` | Correct a detection's track / drop every correction (`.../corrections/last`: the last one) |

```powershell
# Track part of a video: writes every observation as JSON; --draw also writes each frame with its tracks
uv run --no-sync python -m backend.vision.tracking data/samples/smoke/leicester_60s.mkv --start 28 --seconds 3 --draw <dir>
# Compare the trackers on GSR (the detector's output is cached first with --build; see the experiment doc)
uv run --no-sync python -m backend.vision.evaluation player-tracking --split valid --clips held-out --trackers bytetrack,botsort
# Train the re-identification head into models/reid/ (--build caches GSR's features first)
uv run --no-sync python -m backend.vision.evaluation reid-train --build
```

Method, the comparison, tuning and the remaining problems are in [`docs/experiments/player-tracking.md`](./docs/experiments/player-tracking.md); the second pass and the corrections are in [`docs/experiments/tracking-occlusion.md`](./docs/experiments/tracking-occlusion.md).

## Quality scores

`GET /api/incidents/{id}/quality` gives every stage a score from 0 to 100, and the incident one of its own, which says how good the reconstruction is near the offside line: how small the error is there, averaged over the attackers by how near the line they are, times the chance that nothing is simply wrong. It is the same whoever is looked at. Whether someone is offside is in their verdict and its ±. It also gives what the user could confirm for one attacker's answer (`?about=`), which makes the ± smaller or settles a question, and says whether there is enough for a meaningful answer: `enough`, `limited` or `insufficient`, with the reasons. Where the project has measured how often such a result is right, that share is the score. An answer that could be on either side with a ± of a metre or more is called "Not enough to tell", not too close. What each score comes from, and what is only assumed, is in [`docs/experiments/quality.md`](./docs/experiments/quality.md).

## Team classification

[`backend/vision/teams`](./backend/vision/teams) puts every player in one of two teams by the colours they wear. It needs no training. For each player:

- the shirt and shorts (fixed bands of the box, or the detection's segmentation mask when there is one) give a colour histogram: 12 hues, plus 4 grey levels for black, grey and white;
- the grass is left out, using its range of hue, saturation and value measured in each frame. Hue alone would also remove a green kit;
- k-means clusters the confident players in clear view into two kits, and every player takes the nearer kit;
- a margin says how clear-cut that was. Close calls are marked "?" for the user to check.

Goalkeepers wear a kit neither team wears, so the user sets their team. Referees and other people get none. The user can put anyone in team A, team B or neither. A hand-set player stays fixed in their team when the kits are fitted again, and corrections carry over when detecting or tracking again.

**Measured** on SoccerNet GSR's team labels, choosing on `train` and `valid` and scoring `test` once:

- **one frame:** on the three `test` matches, with the detector's own boxes, 97.7% of players get the right team;
- **close calls:** the 2.9% marked as close calls hold 60% of the wrong teams;
- **tracks:** each player's team is held along their track, with a classifier the clip itself teaches from the tracker's appearance embeddings. That cuts wrong teams by a fifth against averaging the colours, and by almost half on a match played half in sun, half in shade;
- **the incident frame** takes the team of a person's track where the track is sure, which cuts that frame's wrong teams by a quarter.

The incident frame's teams are found after detection, kept up to date as roles are corrected, and saved as `teams.json`. Tracking the people also puts every track in a team, saved as `player_track_teams.json`. A track whose colours change team part-way is flagged: it is most likely an identity switch.

| Endpoint | Purpose |
|---|---|
| `POST /api/incidents/{id}/teams` | Classify the incident frame's saved detections |
| `GET /api/incidents/{id}/teams` | `none`, `current` or `stale` (detections changed since), with the teams |
| `PUT`/`DELETE /api/incidents/{id}/teams/members/{detection_id}` | Set a person's team by hand (`{"team": 0, 1 or null}`) / back to automatic |
| `GET /api/incidents/{id}/player-tracks/teams` | The tracks' teams |
| `PUT`/`DELETE /api/incidents/{id}/player-tracks/teams/tracks/{track_id}` | The same, for every frame of a track |

```powershell
# Detect and classify teams in images: writes <name>.teams.png (and .teams.json)
uv run --no-sync python -m backend.vision.teams frame.png --json
# Score on GSR: annotated boxes, or the detector's cached boxes with the tracker (see the experiment doc)
uv run --no-sync python -m backend.vision.evaluation teams --split valid --boxes detections --clips held-out --variants hue
```

The method, every comparison (colour spaces, grass, regions, masks, pooling along tracks, goalkeeper rules) and the limits are in [`docs/experiments/team-classification.md`](./docs/experiments/team-classification.md).

## Ground positions

[`backend/vision/ground_positions`](./backend/vision/ground_positions) puts each detected or tracked person on the pitch from their **feet**, not from the bottom of their box. The bottom of a box is the lowest pixel of either foot (or of a leg stretched towards the camera), and boxes are loose by a few pixels, which at broadcast distance is tens of centimetres along the view. For each person:

1. **Body keypoints.** RTMPose-l, the network of the [2D body landmarks](#body-landmarks), finds the body's keypoints on each person's box, including each foot's ankle, heel and toes. The network used before, [SynthPose](https://huggingface.co/stanfordmimi/synthpose-vitpose-base-hf), can be put back with `DEFAULT_NETWORK` in [`networks.py`](./backend/vision/ground_positions/networks.py), or for one run of the backend with the environment variable `OFFSIDE_GROUND_POSE=synthpose-b`. Pass detection still uses it.
2. **Visible feet.** A foot is used when its keypoints are seen with confidence of at least 0.4.
3. **Ground contact.** Each seen foot point is taken at its height above the pitch when the foot is flat (ankle 10.5 cm, heel 4 cm, toes 3 cm) and dropped to the ground through the calibration's camera. The person is midway between their feet, or at the one foot seen.
4. **Through the calibration.** With the frame's camera (calibrations carry one), heights are exact; with a homography alone they are approximated from the image scale.
5. **Stored** as pitch metres (`x` along the length from the left goal line, `z` across from the top touchline), with a covariance from each method's measured error and the person's distance.

**Hidden feet** fall back, with lower confidence, to whichever of the hips (at their usual 0.85 m height), the lowest band of the segmentation mask, or the box's bottom is predicted surest. Along a track, the frames on either side are surer still: a hidden gap is filled by interpolating between them.

**Lifted feet and jumps** need a track: one frame cannot tell a foot in the air from one on the pitch. Along a track, a ground path is fitted through the foot nearer the camera, leaning on the near side (a lifted foot only ever looks further away). Each foot's height is measured over that path; a foot more than 0.15 m up is lifted and is placed at its height, not on the pitch. A person is **airborne** when every seen foot is at least 0.2 m up and the hips and shoulders have risen at least 0.27 m. While airborne, their ground position is kept apart from their feet: it moves in a straight line, at constant speed, from where they took off to where they landed, and their feet are placed above it.

**Measured** on SoccerNet GSR (no truth for foot positions exists there, so: agreement with the feet, frame-to-frame noise, and jumps checked by eye; details in the experiment doc). The first four are from SynthPose, before RTMPose-l replaced it:

- **the box is systematically off:** on three unseen matches (GSR `test`), where both feet are seen, the box's bottom centre lands a median **0.51 m** from the feet, on average 0.52 m **nearer the camera**. Its bottom edge is about 5 px below where the feet meet the pitch;
- **the feet are no noisier** frame to frame than the detector's boxes (median 0.065 against 0.062 m, smaller tails);
- **hidden feet:** one foot, the hips and the mask land a median 0.23, 0.24 and 0.35 m from the two-feet position; filling a gap along the track, 0.02 m for one frame and 0.10 m for a second. Each position's covariance comes from these errors (40-45% of `test` errors inside one sigma, 39% expected);
- **jumps:** of 9 flagged in 44 clips, 5 are clear headers, 2 false and 2 unclear; real headers in a crowd can be missed;
- **RTMPose-l against SynthPose**, on nine `test` clips: both feet seen on 93.5% of people instead of 90.4%, with slightly less noise (median 0.053 against 0.057 m).

The incident frame's positions are saved as `ground_positions.json`, and go stale when the detections or the calibration change. Tracking the people also estimates every tracked person's keypoints (`player_track_poses.json`); with a camera track, their ground positions along each track are computed (`player_track_positions.json`), and the jumps found.

| Endpoint | Purpose |
|---|---|
| `POST /api/incidents/{id}/ground-positions` | Estimate the incident frame's people's ground positions (needs detections and a calibration) |
| `GET /api/incidents/{id}/ground-positions` | `none`, `current` or `stale`, with the result |
| `POST /api/incidents/{id}/player-tracks/ground-positions` | Compute the tracked people's ground positions (needs tracks with keypoints and a camera track) |
| `GET /api/incidents/{id}/player-tracks/ground-positions` | `none`, `current`, `stale` or `unavailable` (with the reason), with the result |

```powershell
# Put a stored incident frame's people on the pitch: writes ground_positions.preview.png (and .json)
uv run --no-sync python -m backend.vision.ground_positions data/incidents/<id> --json
# Measure on GSR: caches keypoints and reference cameras first (--build), then compares the methods
uv run --no-sync python -m backend.vision.evaluation ground-positions --split valid --build --sweep
```

The method, the measurements, the choices made from them and the limits are in [`docs/experiments/ground-positions.md`](./docs/experiments/ground-positions.md).

## Body landmarks

[`backend/vision/pose`](./backend/vision/pose) finds each detected person's body landmarks in the incident frame: top of the head, nose, eyes, ears, neck, shoulders, elbows, wrists, pelvis, hips, knees, ankles, heels and toes, 26 in all. They are keyed by detection ID. A 3D reconstruction of a player is checked against them: projected back into the frame, its joints should land on them.

- **Model.** The default is RTMPose-l (Halpe-26, Apache-2.0), run through ONNX Runtime (DirectML on any Windows GPU, CUDA on Linux). Five other pretrained models can be chosen, and every model's keypoints are mapped to the same 26 landmarks. A landmark a model lacks is derived (the neck and pelvis, as midpoints) or reported missing. ONNX weights download into `models/pose/` on first use.
- **Comparison.** On COCO-WholeBody people shrunk to broadcast size (100 px tall), RTMPose-l puts 91% of landmarks within 5% of the person's height, 90% of the foot points among them. SynthPose-B (used by pass detection) manages 84%, and ViTPose++-H 94% (without feet). On SoccerNet GSR tracks, RTMPose-l swaps left and right half as often as SynthPose-B.
- **Each person is checked.** In a crowd, a model can put a neighbour's leg on the person whose box it was given. Each person's confident landmarks are checked against their segmentation mask, and the person is marked `clear`, `crowded`, `sparse` (too few landmarks seen to tell) or `doubtful` (landmarks off the person).
- **Hand labels.** About 100 incident players, with crowded ones included, are labelled by hand (head top, nose, neck, joints, heels and boot tips, each visible or hidden). No model's landmarks are shown while labelling. The labels are the truth the models are scored on, along with [3DSP](https://github.com/calvinyeungck/3D-Shot-Posture-Dataset)'s 4,000 annotated broadcast shooters. On 3DSP, ViTPose++-H is clearly the most accurate body model (73% of joints within 5% of the height, against 61% for RTMPose-l). Labels are saved under `data/labels/pose/`.

| Endpoint | What it does |
|---|---|
| `GET /api/pose/models` | The models that can be chosen, the default first, with the landmarks each cannot give |
| `POST /api/incidents/{id}/pose-landmarks[?model=NAME]` | Find the incident frame's people's landmarks (needs detections) |
| `GET /api/incidents/{id}/pose-landmarks` | `none`, `current` or `stale`, with the result |
| `GET /api/labels/pose` | The people to label by hand and how far each is labelled |
| `GET`/`PUT /api/labels/pose/{task_id}` | One person's box and hand labels; replace them |

```powershell
# Compare the pose models: COCO-WholeBody at broadcast size, then GSR tracks (jitter, swaps, coverage, speed)
uv run --no-sync python -m backend.vision.evaluation pose all --clips SNGS-021,SNGS-039,SNGS-087
# The same players under each model's landmarks, side by side
uv run --no-sync python -m backend.vision.evaluation pose sheet --people 8 --crowded
```

The comparison, the choice and the limits are in [`docs/experiments/pose-2d.md`](./docs/experiments/pose-2d.md).

## 3D bodies

[`backend/vision/reconstruction`](./backend/vision/reconstruction) builds a 3D body for each person of the incident frame and puts it on the calibrated pitch. Two aims pull apart here: a body that looks like a real person in the right pose, and a body that agrees exactly with the footage. Three reconstruction styles are kept side by side and compared. Each style's result is saved apart.

**Approach A, appearance first** (`appearance`). [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (Meta, SAM License) recovers a full mesh of the Momentum Human Rig body from the person's crop:

- **Inputs.** The frame is resampled without the calibration's lens distortion. Each person's detector mask is refined (the pixels of anyone nearer the camera removed), and the model gets their box, mask and the calibrated camera's intrinsics.
- **Prompts.** The person's 2D landmarks are given as keypoint clicks, one at a time where the model's estimate misses most, as the model was trained. Confident landmarks on the person's mask are used; doubtful people get none.
- **Placement.** The mesh comes back in the camera's frame at a depth the model guessed from body size, which is **not** a pitch position. It is turned into pitch axes by the calibration and then moved along the camera's rays (which keeps every pixel) until the feet touch the pitch (`contact`). Its height follows from that. Or it keeps the model's own size and stands on the person's ground position (`anchored`). An implausible height (below 1.45 m or above 2.15 m) falls back to the ground position.
- **Checks.** Each body's keypoints are projected back into the frame against the 2D landmarks, and its silhouette is compared with the mask (IoU, nearer people left out). The model's own depth is compared with the image-consistent one.
- **Output.** `bodies_appearance.json` (placement, checks, the model's parameters) and `bodies_appearance.glb` (glTF 2.0 in pitch metres, one mesh per person named by key; it opens in Blender).

**Approach B, geometry first** (`geometric`, [`reconstruction/geometric`](./backend/vision/reconstruction/geometric)). The person's 2D landmarks are fitted as a 3D skeleton (the 26 canonical landmarks as joints) by minimising `E = w_r E_reprojection + w_b E_bone + w_g E_ground + w_p E_pose + w_t E_temporal`:

- **Reprojection.** Each joint projected through its frame's camera (the calibration in the incident frame, the camera track in the others) against its 2D landmark, robust to outliers.
- **Bones.** Lengths from human proportions times a fitted stature, the same in every frame and on both sides. For RTMPose-l the proportions are measured on real tracked footage (`geometric proportions`, stored in `reconstruction/geometric/proportions/`); other 2D models use an anthropometric template.
- **Ground.** The lower foot's sole on the pitch (or at the airborne height), a planted foot on it, the feet's centre at the person's ground position within its covariance, nothing below the pitch.
- **Pose.** Joint limits (knees bend backwards, hips, ankles, trunk twist), a soft upright trunk, and a weak pull of each limb towards a standing pose, which only decides what the image leaves open.
- **Temporal.** Accelerations and the body's speed across the neighbouring frames of the person's track (their keypoints from the tracking job, moved onto the 2D landmark model's definitions).
- **Uncertainty kept.** Depth is not observable from one view. Other solutions are tried (elbows, wrists and knees flipped in depth, feet and head mirrored, the 2D's left and right swapped), and those that fit nearly as well are kept. Every joint has a Laplace spread (overall, along the camera ray, relative to the pelvis) and an ambiguity.
- **Output.** `bodies_geometric.json` (joints, uncertainty, alternatives, energies, bone lengths, every frame of the window) and `bodies_geometric.glb`: a mannequin of rods and balls, thin where a joint was not seen or is ambiguous. The weights, the window (0-10 frames each side) and the hypotheses can be set.

**Approach C, hybrid** (`hybrid`, [`reconstruction/hybrid`](./backend/vision/reconstruction/hybrid)). Approach A's body, corrected by approach B's geometry. SAM 3D Body's mesh starts where A's `contact` placement puts it. Then the whole body is moved, scaled and turned, and its joints rotated a little, through the body model itself (MHR, differentiable in torch), to minimise `E = w_r E_reprojection + w_g E_ground + w_s E_stature + w_u E_upright + w_p E_pose`:

- **Reprojection.** The body's landmarks through the calibrated camera against the 2D landmarks. RTMPose-l's landmarks are first moved to the body model's definitions (its shoulders sit lower and its hips higher than MHR's; measured, stored in `reconstruction/hybrid/offsets/`).
- **Ground.** The lower foot's lowest vertex on the pitch (or at the airborne height), a planted foot on it, nothing below it, and the feet's centre at the ground position within its covariance.
- **Stature, upright, pose.** A height prior, a softly upright trunk, and the model's own pose and facing as the prior. Shape and proportions are never changed.
- **Output.** `bodies_hybrid.json`: the start (A) beside the fit; what changed (moved, along the camera ray, size, turn, facing, lean, pose); Laplace spreads of the height and the body's place. `bodies_hybrid.glb` holds the fitted meshes. The weights can be set, and whether the landmark offsets are used.

**Over neighbouring frames** ([`reconstruction/temporal`](./backend/vision/reconstruction/temporal)). Approach C can fit each person over ±2, ±4 or ±8 frames of their player track (`frames=`; default none). Each frame is read from the video, RTMPose-l and the detector's mask are run on the track's box, and SAM 3D Body on each frame. The person's frames are then fitted together: one height, their shape locked to the mean, and the landmarks' acceleration in the world as an energy term (100 m/s²). The incident frame's body is saved as usual, with the frames used, the one height beside A's frame-by-frame heights, and the jitter before and after. It needs the player tracks, the camera track and the video, and takes about 2-3 s per person per neighbouring frame.

On held-out 2D landmarks over 65 tracked players:

- frame by frame, A's pelvis jitters at 49 m/s² and C's pose at 30 m/s²;
- over the sequence, C's pose is at 15 m/s² and the pelvis at 13 m/s², and it agrees with the hidden landmarks at least as well as either per-frame method;
- smoothing SAM 3D Body's own pose (the SAM-Body4D recipe) at 8 Hz, with one size, is just as free;
- 2D-to-3D lifting networks (VideoPose3D, MotionBERT), tried and since removed, were smooth but 2-5 times further from the image.

**Confidence and quality, every approach** ([`reconstruction/summary.py`](./backend/vision/reconstruction/summary.py), [`confidence.py`](./backend/vision/reconstruction/confidence.py)). Each reconstructed person carries the same `summary`: the method, the ground position, the scale, the orientation (facing on the pitch, lean), a quality score (0-1, with its components) and each landmark's confidence. A landmark's confidence multiplies the 2D model's confidence, the body's agreement with the 2D landmark, its visibility (behind the own body, behind a nearer person's mask or body, outside the frame) and, for B, its spread. It is high, medium or low, with the reason. Every mesh vertex carries its part's confidence (`_CONFIDENCE` in the glTF file). The app can colour the bodies by it (**How sure each part is**). On the 30 hand-labelled players done so far, it finds the parts the labeller marked hidden far better than the 2D model's confidence (AUROC 0.69 against 0.51) and ranks the projected errors (0.80); its constants wait for more labels.

**Done ahead.** The app does the first rebuild's work (`POST /api/projects/{id}/preparation`) before it is asked for: beside following the ball, or as soon as nothing else needs the graphics card. No bodies are saved and nothing shows them; what the models found stays in the cache, so the rebuild at the Bodies step only has to put it together. Whoever is corrected in between is made again then. Any other job that needs a model stops it. Measured on one incident (11 people, Arc 130V, 16 GB of memory shared with the graphics card, nothing loaded at the start, one run each): a rebuild took 64 s from nothing and 3 s after the preparation, which itself took 64 s. The people stood in the same places. Beside the ball the two took 87 s together, against 106 s one after the other, with the same ball in every frame; free memory was then under 0.5 GB for about half of it. It is not done beside following the players, whose models leave too little memory.

**Quick bodies.** Approach A alone, from the chosen frame, is the fast one (about 27 to 36 s from nothing for the same 11 people, most of it loading). `POST /api/projects/{id}/preview` makes them and marks them `preview: true`: no verdict is given on them (`offside/doubts.py`, `preview`), the pipeline still counts the bodies as missing, and the first full rebuild removes them. The app does not use them; they are kept for what needs bodies fast.

**Setup.** The model code is vendored in `third_party/sam_3d_body` (changed to run on any device and without PyTorch Lightning) and needs the `body3d` extra (`uv sync --extra xpu --extra body3d`). The checkpoints (`facebook/sam-3d-body-dinov3`, the default, and `facebook/sam-3d-body-vith`) are gated on Hugging Face. Request access with your account, log in (`hf auth login`), and the first reconstruction downloads them (about 3 GB). The model takes about 2.5 GB of GPU memory (2.9 GB at its peak). A downloaded checkpoint is used as it is, without asking Hugging Face for a newer one ([`loading.py`](./backend/vision/reconstruction/loading.py)): delete it from the Hugging Face cache to fetch it again. When the GPU is full, the backend's other idle models (detector, pose networks) are released and reload on their next use.

| Endpoint | What it does |
|---|---|
| `GET /api/body/models` | The body models, the default first, and whether each can run here |
| `POST /api/incidents/{id}/bodies[?approach=appearance&model=&prompts=worst\|all\|none&placement=contact\|anchored&people=all\|roles&mask=true]` | Reconstruct the people with approach A (needs detections and a calibration with a full camera) |
| `POST /api/incidents/{id}/bodies?approach=geometric[&window=3&hypotheses=true&w_reprojection=1&w_bone=1&w_ground=1&w_pose=1&w_temporal=1&proportions=measured\|template&people=all\|roles]` | Fit approach B's skeletons (needs 2D landmarks or ground positions; uses tracks, their keypoints and the camera track when there are) |
| `POST /api/incidents/{id}/bodies?approach=hybrid[&model=&prompts=worst&mask=true&w_reprojection=1&w_ground=1&w_stature=1&w_upright=1&w_pose=1&offsets=measured\|none&frames=0&people=all\|roles]` | Reconstruct with approach A's model and fit it (approach C; same needs as A, uses the 2D landmarks and ground positions; `frames` > 0 fits each person over that many neighbouring frames each side, which needs the player tracks, the camera track and the video) |
| `GET /api/incidents/{id}/bodies[?approach=appearance\|geometric\|hybrid]` | `none`, `current` or `stale`, with the result |
| `GET /api/incidents/{id}/bodies/{approach}.glb` | The meshes |

```powershell
# Score the bodies, projected into the frame, on the hand-labelled players (beside the 2D models)
uv run --no-sync python -m backend.vision.evaluation pose labelled --models rtmpose-l-halpe26
uv run --no-sync python -m backend.vision.evaluation body labelled --prompts none,worst
uv run --no-sync python -m backend.vision.evaluation body report

# Approach B: known 3D poses (SAM 3D Body's) projected with noise, then its projections on the labelled players
uv run --no-sync python -m backend.vision.evaluation geometric truth
uv run --no-sync python -m backend.vision.evaluation geometric synthetic --report data/reports/geometric-synthetic.json
uv run --no-sync python -m backend.vision.evaluation geometric labelled --window 0,3 --proportions measured,template
# Bone proportions of the 2D model: run it on every tracked player, check the method, validate held out, store
uv run --no-sync python -m backend.vision.evaluation geometric proportions-collect
uv run --no-sync python -m backend.vision.evaluation geometric proportions-synthetic
uv run --no-sync python -m backend.vision.evaluation geometric proportions-validate
uv run --no-sync python -m backend.vision.evaluation geometric proportions --save

# Approach C: 2D landmarks held out from the model and the fit; the 2D model's definition offsets; the labelled players
uv run --no-sync python -m backend.vision.evaluation hybrid-bodies holdout --report data/reports/hybrid-holdout.json
uv run --no-sync python -m backend.vision.evaluation hybrid-bodies offsets --save
uv run --no-sync python -m backend.vision.evaluation hybrid-bodies labelled

# Over consecutive frames: per-frame vs smoothed SAM 3D Body, C over the sequence; then the labelled players
uv run --no-sync python -m backend.vision.evaluation temporal-bodies prepare
uv run --no-sync python -m backend.vision.evaluation temporal-bodies holdout --report data/reports/temporal-holdout.json
uv run --no-sync python -m backend.vision.evaluation temporal-bodies labelled

# Body part confidence: does it rank the errors, and find the parts labelled hidden?
uv run --no-sync python -m backend.vision.evaluation body-confidence labelled --report data/reports/body-confidence.json
uv run --no-sync python -m backend.vision.evaluation body-confidence report
```

The design, what is measured and what is not yet are in [`docs/experiments/body-appearance.md`](./docs/experiments/body-appearance.md) (approach A), [`docs/experiments/body-geometric.md`](./docs/experiments/body-geometric.md) (approach B), [`docs/experiments/body-hybrid.md`](./docs/experiments/body-hybrid.md) (approach C), [`docs/experiments/body-temporal.md`](./docs/experiments/body-temporal.md) (over consecutive frames) and [`docs/experiments/body-confidence.md`](./docs/experiments/body-confidence.md) (confidence, quality, the uncertainty view).

## World scene

[`backend/vision/world`](./backend/vision/world) puts every reconstructed object of the incident frame in one world frame, the 3D scene's: `x` along the pitch from the left goal line, `y` up, `z` across from the top touchline, in metres. The conversions between the frames (image, undistorted image, camera, body model, world, pitch) are written once, in `frames.py`, and whole objects move by composable similarity transforms (`transform.py`). Ground projection, body placement and the temporal fits call these functions instead of repeating the algebra.

Each object (person, body, ball) records the steps that took it into the world:

1. where it was seen;
2. the frame its estimate was in;
3. the transform into the world;
4. its root (feet, ball centre) against its estimated pitch position;
5. the corrections, applied or only reported;
6. its final world coordinates.

Bodies keep their reconstruction's place by default (`align=image`, the offset from the ground position is reported), or are moved onto their ground positions (`align=ground`). The 3D draws every object where the world scene puts it.

| Endpoint | What it does |
|---|---|
| `GET /api/incidents/{id}/world[?approach=appearance\|geometric\|hybrid&align=image\|ground]` | The world scene now: the selection's people and ball, the camera and, with `approach`, that reconstruction's current bodies |
| `POST /api/incidents/{id}/world[?approach=&align=]` | Build it and store it (`world.json`) |
| `GET /api/incidents/{id}/world/stored` | The stored scene |

The frames, the steps and the choices are in [`docs/experiments/world-coordinates.md`](./docs/experiments/world-coordinates.md).

### Players

Each person keeps their **ground projection** (the pitch point under them) apart from their **body** ([`world/people.py`](./backend/vision/world/people.py)). The ground projection comes from their feet; while their player track has them in the air, it is the track's point under their body, which a jump does not move. A body adds its joints in the world, a root frame (the pelvis, upright, turned to the body's estimated facing) and its feet. Each foot on the pitch is matched with the foot the ground positions saw on that side (or the other side, when the 2D landmarks swapped them); their offset is what `align=ground` moves the body by. Vertically, a person their track has on the pitch has their lowest point put on it, one in the air has it at the track's height, and without a track only a body sunk into the pitch is lifted. People without a body stand at their ground projection, raised to their track's height when they jump.

### The ball in 3D

The pitch homography of a ball in the air puts it on the pitch beyond where it is. The ball is put on its ray at a height read from its path ([`world/ball.py`](./backend/vision/world/ball.py)): its detections in the neighbouring frames, each through its own frame's camera (the camera track), are fitted by a path that may break at the pass, rolling or in flight (gravity and air drag) on each side, with the ball's position continuous across the break and its apparent size as a distance cue. Flight must beat rolling clearly (BIC); otherwise the ball is on the pitch. Without a ball track it is assumed on the pitch.

| Endpoint | What it does |
|---|---|
| `PUT /api/incidents/{id}/selection/ball` | `{"image": [u, v]}`, `{"height_m": 2.1}` or `{"under_image": [u, v]}` (the pitch point under the ball) |
| `DELETE /api/incidents/{id}/selection/ball/height` | Back to the system's height |

```powershell
uv run --no-sync python -m backend.vision.evaluation ball-height synthetic [--trials 40] [--seed 0] [--no-size]
uv run --no-sync python -m backend.vision.evaluation ball-height incidents
```

The design and the measurements are in [`docs/experiments/world-objects.md`](./docs/experiments/world-objects.md).

### Goals and the recording camera

The world scene has both goals ([`world/goals.py`](./backend/vision/world/goals.py)), built from the calibration's pitch size: posts and crossbar where the Laws (and the camera fit's goal frame) put them, and an assumed 2 m box net with its supports. It also has the camera that recorded the video ([`world/camera.py`](./backend/vision/world/camera.py)): its pose, intrinsics, lens, pan, tilt and roll, the rays through the frame's corners and the part of the pitch the frame shows. The goals need only the pitch size; the camera needs a calibration with a full camera.

Details and checks: [`docs/experiments/world-goals-camera.md`](./docs/experiments/world-goals-camera.md).

### Reprojection check

With a full camera, the world scene is drawn back into the frame it was built from ([`world/reprojection.py`](./backend/vision/world/reprojection.py)), each object where the scene finally put it: every joint of each body (head, shoulders, elbows, wrists, hips, knees, ankles, feet) through the recording camera, lens included, against the 2D landmark the frame shows. The comparison is in pixels and as a share of the player's size. Each body region gets a median, and the mesh is compared with the detection's box and the detector's mask. The disagreement is split into a shift of the whole figure (where it stands), a difference in size (its depth along the rays) and what is left (the pose). A person without a body has their ground point compared with their feet; the ball has its centre and apparent size compared with its detection. Hand-labelled players (`data/labels/pose`) are compared with their labels too. Each person gets a verdict (consistent, check, inconsistent, unchecked) with its reasons. `GET /api/incidents/{id}/world` returns it as `reprojection`, and the stored scene keeps it.

This is a consistency check: a body that cannot redraw its player is wrong somewhere, while one that can may still be at the wrong depth. The bodies were also fitted to these landmarks. Results: [`docs/experiments/world-reprojection.md`](./docs/experiments/world-reprojection.md).

### The final scene

The **final scene** ([`backend/api/scene.py`](./backend/api/scene.py)) is one self-contained document per incident. It holds the world scene, the selection's people, roles and ball, the bodies' meshes and the frame it shows. It also lists each part it was made from (frame, calibration, camera, detections, tracks, bodies, ball, goals, offside boundary), each `ok`, `partial` or `missing` with why, and the **checks** it fails ([`world/coherence.py`](./backend/vision/world/coherence.py)): people inside each other, off the pitch, in the ground or floating, implausible statures, bodies standing far from the feet seen, players the reprojection does not redraw. A scene needs detections and a calibration; everything else is used when present and reported when missing. Bodies default to the reconstruction the user measures offside on, else the first current one of hybrid, appearance and geometric. The scene carries the [offside analysis](#offside-analysis) of what it shows: the boundary, the margins and, when the user corrected anything, the system's own estimate as well. Storing a scene keeps both.

| Endpoint | What it does |
|---|---|
| `GET /api/incidents/{id}/scene[?approach=auto\|none\|appearance\|geometric\|hybrid]` | The final scene now, with `stored_current` |
| `POST /api/incidents/{id}/scene[?approach=]` | Build and store it (`scene.json`, `scene_bodies.glb`) |
| `GET /api/incidents/{id}/scene/stored`, `.../scene/stored/bodies.glb` | The stored scene and its meshes |
| `GET /api/scenes` | Every incident with what it has towards a scene |

```powershell
# Every saved incident's scene: its parts, checks and reprojection error (--store to store them)
uv run --no-sync python -m backend.vision.evaluation final-scenes --report data/reports/final-scenes.json
```

Details and results on the saved incidents: [`docs/experiments/final-scene.md`](./docs/experiments/final-scene.md).

## Offside selection

[`backend/vision/selection`](./backend/vision/selection) decides who and what the offside calculation uses. From the saved detections, teams, ground positions and calibration it suggests:

- **the passer:** the player nearest the ball, within 2 m. When an opponent is about as near, it says that both went for it;
- **the direction and the attacking team:** from the goalkeeper or the half the players are in, and from the passer;
- **the defenders and attackers that matter:** those around the second-last opponent, each with the reason;
- **whom the pass was for:** from the ball's flight and everyone's movement after it, once the play was followed. It only decides whose answer is shown first.

The receiver is [measured](./docs/experiments/pass-receiver.md); the other rules are choices and are not. All of them can be corrected, along with where people stand, people who were missed and the ball. Only corrections are stored (`selection.json`): the selection is made again from the latest results each time.

| Endpoint | What it does |
|---|---|
| `GET` / `DELETE /api/incidents/{id}/selection` | The selection now / drop every correction |
| `PUT` / `DELETE /api/incidents/{id}/selection/attack/team`, `.../attack/direction` | Who attacks, and which way |
| `PUT` / `DELETE /api/incidents/{id}/selection/members/{key}/role`, `.../placement` | A person's part (`passer`, `attacker`, `defender` or `null`), and where they stand |
| `PUT` / `DELETE /api/incidents/{id}/selection/receiver` | Whom the pass was for: `{"key": "det_004"}` |
| `POST /api/incidents/{id}/selection/people` | Add a person the detector missed (`DELETE .../people/{key}` removes them) |

The rules are in [`docs/experiments/offside-selection.md`](./docs/experiments/offside-selection.md). The ball's routes are under [The ball in 3D](#the-ball-in-3d).

## Offside analysis

[`backend/vision/offside`](./backend/vision/offside) works out the offside boundary and each attacker's margin to it, at the frame the ball is played. It is a calculation of its own, separate from the 3D:

- **The attack**: the selection's attacking team and direction (suggested, or chosen by the user), and one axis that always grows towards the goal attacked.
- **The second-last opponent**: every opponent, goalkeeper included, is measured at the part of their 3D body nearest that goal line, without the arms below the armpit, and sorted. People standing off the pitch are left out unless the user says that they count, and anyone can be left out. When the goal and its goalkeeper are out of the frame, one opponent is assumed to be behind everyone in view; the user can correct how many.
- **The ball**: at its reconstructed height, on the same axis, and how far ahead of or behind the second-last opponent it is.
- **The boundary**: at the ball or the second-last opponent, whichever is nearer the goal line.
- **The margin**: for each attacker, every eligible body part against the boundary, in centimetres (positive: beyond it). The head, trunk, pelvis, legs and feet count, the arms do not.
- **The uncertainty**: a ± for every margin, broken down by source (calibration, camera, where people stand, body reconstruction, ball, moment of the pass). A margin smaller than its uncertainty is called *indeterminate*: `+8 cm ± 15 cm` is not an offside position.

It needs detections, a calibration and teams. Without current 3D bodies people are measured where they stand, which is less accurate and marked so. Without the ball the boundary is a lower limit, and nobody is called offside. It is a geometric estimate of a position, not a decision that an offence happened.

**Correcting it.** By hand you can set the ball, the second-last opponent, the reconstruction everyone is measured on, the body part a person is measured at (optionally marked on the frame) and the boundary itself. This is for what is visibly wrong: placing things by eye is usually less accurate than the calculation, and no correction makes the result more certain. The system's own estimate is always calculated too and shown beside the corrected one.

| Endpoint | What it does |
|---|---|
| `GET /api/incidents/{id}/offside[?approach=auto\|none\|appearance\|geometric\|hybrid]` | The attack, the ranked opponents, the second-last and the ball (`inputs`); the boundary, the margins and their uncertainty (`result`); the user's `corrections` and, with any, the system's own estimate (`automatic`) |
| `PUT` / `DELETE /api/incidents/{id}/offside/second-last` | Name the second-last opponent: `{"key": "det_003"}` |
| `PUT` / `DELETE /api/incidents/{id}/offside/opponents/{key}` | Whether an opponent counts for the line: `{"counts": false}` for one off the pitch with the referee's permission, `true` for one who left it without |
| `PUT` / `DELETE /api/incidents/{id}/offside/bodies` | What everyone is measured on: `{"bodies": "geometric"}`, or `"none"` |
| `PUT` / `DELETE /api/incidents/{id}/offside/parts/{key}` | The body part a person is measured at: `{"part": "left foot"}`, with `"image": [u, v]` to mark it |
| `PUT` / `DELETE /api/incidents/{id}/offside/boundary` | The boundary: `{"x_m": 88.2}`, or a pitch point it goes through, `{"image": [u, v]}` |
| `PUT` / `DELETE /api/incidents/{id}/selection/opponents-out-of-view` | How many opponents are out of the frame: `{"count": 1}` |

```powershell
# Check the arm boundary against the body model (needs SAM 3D Body's weights)
uv run --no-sync python -m backend.vision.evaluation arm-boundary
# How far two people's distance is off through the calibration (needs SoccerNet's calibration data)
uv run --no-sync python -m backend.vision.evaluation offside-errors calibration --split test
# The same people by different body reconstructions, and the margins on the saved incidents
uv run --no-sync python -m backend.vision.evaluation offside-errors bodies
uv run --no-sync python -m backend.vision.evaluation offside-errors incidents
```

The rules, choices and results are in [`docs/experiments/offside-analysis.md`](./docs/experiments/offside-analysis.md).

## Ball detection and tracking

[`backend/vision/ball`](./backend/vision/ball) finds the ball in each frame and follows it through the frames around an incident.

**Detection.** The ball has its own detector: a small network (ResNet-18 with a CenterNet heatmap head) that looks for nothing but the ball, at the frame's full resolution. It also looks at the frames before and after, which helps with blurred, fast balls. Each detection is the ball's centre, its size, a confidence and the frame's timestamp. Several candidates per frame are kept, for the tracker to choose from. On three unseen SoccerNet GSR matches it finds the ball among its candidates in 90% of frames (AP 74.7), against 77% (AP 65.6) for the role detector's ball class and 67% (AP 41.2) for COCO RF-DETR. Its weights are `models/ball/ball-heatmap.pt` (trained with `backend.vision.ball.train`); without them the app falls back to the role detector's ball class, with a warning. Where the ball is not clearly seen at the incident, the role detector looks for it too in the 25 frames around it, on overlapping tiles, as it finds more of the balls at someone's feet (about 10 s, then cached).

**Tracking.** Many possible paths through the candidates are followed at once, with a Kalman filter and the camera's pan and zoom taken out, and the best one over the whole clip is chosen at the end: what comes after a kick decides what happened at it. A weak candidate counts where it goes on with the ball's motion, so the ball is kept when it is only faintly visible after a kick or a header. Every point says how it was obtained:

- **detected:** the ball was found in that frame;
- **interpolated:** bridged between two detections.

Each point carries an uncertainty in pixels and a reliability measured on validation clips. On three unseen matches the track is right in 83% of the frames with a ball, at 89% precision. Older tracks can also have points *followed* by optical flow or *predicted* after the last detection, which were far less reliable.

Tracking runs in the background and is saved as `ball_track.json`.

| Endpoint | Purpose |
|---|---|
| `POST /api/incidents/{id}/ball-track` | Start: `{"video_id": ..., "before_s": 4, "after_s": 4}` |
| `GET /api/incidents/{id}/ball-track` | Progress, then the saved track |
| `GET /api/incidents/{id}/ball-track/record` | The saved track: every point and every frame's candidates |
| `GET /api/incidents/{id}/ball-track/frames/{frame_index}` | One frame's point (with its source) and candidates |

```powershell
# Train the ball network (about an hour on an Arc 130V; --resume continues after a crash)
uv run --no-sync python -m backend.vision.ball.train --frames 3 --iterations 8000 --workers 2 --out models/ball/ball-heatmap-f3.pt
# Make it the app's detector
Copy-Item models/ball/ball-heatmap-f3.pt models/ball/ball-heatmap.pt; Copy-Item models/ball/ball-heatmap-f3.json models/ball/ball-heatmap.json
# Benchmark a ball detector on GSR frames (heatmap, or --detector rfdetr [--weights ...] [--tiles 2x2])
uv run --no-sync python -m backend.vision.evaluation ball --detector heatmap --clips heldout
# Score ball tracking on GSR clips (candidates cached first with --build)
uv run --no-sync python -m backend.vision.evaluation ball-tracking --split valid --ball-cache data/reports/ball/cache-f3 --build
```

The comparison of detectors is in [`docs/experiments/ball-detection.md`](./docs/experiments/ball-detection.md), the tracker's design and measurements in [`docs/experiments/ball-tracking.md`](./docs/experiments/ball-tracking.md).

## Pass detection

[`backend/vision/passes`](./backend/vision/passes) finds the touches of the ball in a video, or a stretch of it, and the frame of each contact. It works in two stages:

1. **Candidates.** Breaks in the ball's path, the feet and heads near the ball there, and the optional T-DEED ball-action spotter are weighed together into a confidence for each touch.
2. **The contact frame.** Every frame within four of a candidate is ranked, and the most likely few are listed for you to choose from.

The touches are then linked into **passes**: who played the ball, whether a team-mate or an opponent had it next, whom it was likely for, where the ball went, and how sure. Shots that are close-ups are not searched.

The frame wanted is the middle one of the contact. On the three hand-labelled clips so far (31 contacts, each clip scored by a model fitted on the other two), the first choice is exact for 65% and within one frame for 97%. That is little data. After ten frames of the ball's flight the receiver is right for 81% of passes that arrive, on matches held out; the team-mate nearest the passer is for 30%. On 51 stretches of three whole matches, 88% of the labelled passes were found ([how that was measured](./docs/experiments/pass-reliability.md)).

Ten seconds of video take 60 to 95 s on an Arc 130V, and the first scan after the app starts about half a minute more. A longer scan takes about 0.26 s a frame: more than three minutes for 30 s, about five hours for a 45-minute half. It can be stopped and resumed.

In the app this is **Find passes**. The models are fitted on, and scored against, contacts labelled by hand (**Labels** in the [developer tools](#developer-tools)).

| Endpoint | What it does |
|---|---|
| `POST /api/videos/{video_id}/pass-scans` | Start: `{"start_pts": ..., "end_pts": ...}`, or neither for the whole video |
| `GET /api/videos/{video_id}/pass-scans`, `.../pass-scans/{scan_id}` | The video's scans; one scan's touches and passes so far |
| `POST /api/videos/{video_id}/pass-scans/{scan_id}/stop`, `.../resume` | Stop it, carry on |

```powershell
# Can the optional spotter run here?
uv run --no-sync python -m backend.vision.passes.spotter --check
# Score on the labelled clips; after labelling more, refit the touch model and the frame model
uv run --no-sync python -m backend.vision.evaluation pass-detection --split valid --stage ab --spotter --refine
uv run --no-sync python -m backend.vision.evaluation pass-detection --split valid --stage ab --spotter --fit
uv run --no-sync python -m backend.vision.evaluation pass-detection --split valid --stage ab --spotter --fit-frames
```

The method, the labelling rules and the measurements are in [`docs/experiments/pass-detection.md`](./docs/experiments/pass-detection.md), and those of the passes and their receivers in [`docs/experiments/pass-receiver.md`](./docs/experiments/pass-receiver.md):

```powershell
# Whom a pass was for, on SoccerNet GSR (--fit: fit it on train again); the scan's own passes
uv run --no-sync python -m backend.vision.evaluation pass-receiver --split valid
uv run --no-sync python -m backend.vision.evaluation pass-receiver --pipeline
```

## Tests

### Backend (pytest)

From the repo root:

```powershell
uv run --no-sync pytest                 # whole suite
uv run --no-sync pytest tests/unit      # one folder
uv run --no-sync pytest -k "<pattern>"  # subset
```

`tests/unit` holds the calculations and models, `tests/integration` the API routes.

### Frontend (Vitest)

From `apps/web`:

```powershell
pnpm exec vitest run      # run once
pnpm exec vitest          # watch mode
pnpm exec vitest --ui     # Vitest UI in the browser
```

There is no `test` script, and `pnpm test` ends without an error and without running anything.

Config is colocated in [`apps/web/vite.config.ts`](./apps/web/vite.config.ts). The setup file at [`apps/web/src/test/setup.ts`](./apps/web/src/test/setup.ts) loads `@testing-library/jest-dom` matchers. Environment is `jsdom` with `globals: true`, so `describe` / `it` / `expect` are available without imports.

### Sanity check post-install

```powershell
# Python side - confirm torch sees the right backend
uv run --no-sync python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('xpu', torch.xpu.is_available())"

# Frontend side - confirm everything resolves
cd apps/web
pnpm exec tsc -b
pnpm exec vitest --version
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributors sign a short [agreement](CLA.md) on their first pull request.

## Licence

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). You may use, study, change and share it. If you share a changed version, or run one as a service that other people use over a network, you must make its source available under the same licence.

[LICENSE-EXCEPTIONS.md](LICENSE-EXCEPTIONS.md) adds to it. It allows combining the project with SAM 3D Body, DINOv3 and a few closed libraries, whose terms conflict with the AGPL. It also asks you to keep the credit to this project, and to mark changed versions as changed.

Third-party code and models used by the project, and their licences, are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
