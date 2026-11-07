# offside-reconstruction

## Setup

### Backend

One-time system installs (run in a regular PowerShell, then fully restart VS Code so the integrated terminal picks up the new PATH):

```powershell
winget install --id Python.Python.3.11 -e --source winget
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
winget install --id Intel.OneAPI.BaseToolkit -e   # XPU only
```

#### uv

Then sync the project environment with uv. Pick the extra that matches your hardware:

```powershell
uv sync --extra xpu     # Intel Arc / Intel GPUs
uv sync --extra cu124   # NVIDIA (CUDA 12.4)
uv sync --extra cpu     # CPU only
```

`uv sync` creates `.venv/`, installs every dependency pinned in `uv.lock`, and pulls the right `torch` / `torchvision` wheels from the matching PyTorch index. Switching backends later is just rerunning `uv sync` with a different `--extra`.

Run anything inside the environment with `uv run`, e.g.:

```powershell
uv run python -c "import torch; print(torch.__version__, torch.xpu.is_available())"
uv run pytest
```

#### pip fallback (skip if using uv sync)

If you're not using uv, [`requirements.txt`](./requirements.txt) lists the full dependency set with minimum versions. `torch` and `torchvision` need to come from the matching PyTorch wheel index, so install them first with the right `--index-url`, then the rest:

```powershell
# XPU (Intel Arc)
pip install --index-url https://download.pytorch.org/whl/xpu torch torchvision
pip install -r requirements.txt

# CUDA 12.4
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision
pip install -r requirements.txt

# CPU only
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

### Frontend

The web app lives at [`apps/web`](./apps/web). It's a Vite + React 19 + TypeScript project with React Three Fiber and drei for 3D, Vitest + Testing Library for tests, and Oxlint for linting.

#### One-time system installs

```powershell
winget install --id OpenJS.NodeJS.LTS -e
```

Node 26 LTS ("Lithium") is what the winget LTS package currently resolves to. Corepack is **not** bundled with Node 25+, so install pnpm directly:

```powershell
npm install -g pnpm
```

If you prefer the Corepack-managed workflow (per-project pnpm versions via `package.json`'s `packageManager` field), install it separately first:

```powershell
npm install -g corepack
corepack enable
corepack prepare pnpm@latest --activate
```

#### Install dependencies

```powershell
cd apps/web
pnpm install
```

`pnpm install` reads `pnpm-lock.yaml` and reproduces the exact dependency tree, same spirit as `uv sync`.

#### Dev / test / lint / build

```powershell
pnpm dev        # Vite dev server with HMR
pnpm test       # Vitest (jsdom + Testing Library)
pnpm lint       # Oxlint
pnpm build      # TypeScript project build + Vite production bundle
pnpm preview    # Serve the built bundle locally
```

#### Notes

- **Vitest config is colocated** in [`apps/web/vite.config.ts`](./apps/web/vite.config.ts) via `defineConfig` from `vitest/config`. Setup file is [`apps/web/src/test/setup.ts`](./apps/web/src/test/setup.ts).
