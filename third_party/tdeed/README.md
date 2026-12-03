# T-DEED (vendored, inference only)

The model code of **T-DEED: Temporal-Discriminability Enhancer Encoder-Decoder for Precise Event Spotting in Sports Videos** (Artur Xarles, Sergio Escalera, Thomas B. Moeslund, Albert Clapés), the winner of the SoccerNet 2024 Ball Action Spotting challenge.

- **Upstream:** <https://github.com/arturxe2/T-DEED>, commit `d953b4de8a2ad941c565e1683c5b07255cbe644e`.
- **Licence:** GPL-3.0 ([LICENSE](LICENSE)). Parts derived from E2E-Spot (James Hong et al.) are BSD-3-Clause ([LICENSE-E2E-Spot](LICENSE-E2E-Spot)).

**What is here:** only what inference needs:

- `model.py`, `modules.py`, `shift.py`, `impl/gsm.py`, `impl/gsf.py` from upstream `model/`;
- the `SoccerNetBall_challenge1` configuration;
- the class lists of SoccerNet Ball Action Spotting (the model's first head) and SoccerNet action spotting (its second, pre-training head).

Training, datasets and evaluation are left out.

**Changes from upstream:** to run on any PyTorch device (Intel XPU, CUDA, CPU) and to import as a package. Each changed file says what changed at its top:

- `model.py`:
  - relative imports;
  - no ImageNet download for the backbone;
  - the second head moves to the model's own device instead of `.cuda()`;
  - device-neutral `torch.autocast`.
- `shift.py`: relative imports.
- `impl/gsm.py`: zero padding with `torch.zeros_like` instead of `torch.cuda.FloatTensor`.

`model.py`, `modules.py` and `impl/gsf.py` are otherwise unchanged; the rest of upstream is not included.

**How it is used:** the project calls it only through `backend/vision/passes/spotter.py`. It is optional: the app runs without it, and removing this folder and that module removes it entirely.

**Checkpoint:** published by the authors (see the upstream README), placed at `models/spotter/SoccerNetBall_challenge1/checkpoint_best.pt`. Needs the `timm` package (`spotter` extra).
