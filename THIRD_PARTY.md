# Third-party code and models

The project itself is licensed under the AGPL-3.0 ([LICENSE](LICENSE)), with the additions in [LICENSE-EXCEPTIONS.md](LICENSE-EXCEPTIONS.md). It includes or uses the following third-party code and models, under their own licences. The licences of the models are taken from their published model cards or READMEs (checked 2026-12-02).

The terms of these parts conflict with the AGPL, and the exception in LICENSE-EXCEPTIONS.md allows combining them with the project: SAM 3D Body with its checkpoints and the files made from them, DINOv3, NVIDIA's CUDA libraries, Intel's oneAPI and oneMKL libraries, and Microsoft's DirectML and Visual C++ runtime.

## Code included in this repository

| Component | Where | Licence | Source |
|---|---|---|---|
| T-DEED (inference code for the ball-action spotter) | `third_party/tdeed/` | GPL-3.0; parts derived from E2E-Spot are BSD-3-Clause (both licence texts are in that folder) | [arturxe2/T-DEED](https://github.com/arturxe2/T-DEED) at commit `d953b4de8a2ad941c565e1683c5b07255cbe644e`, changed to run on any device (each change is marked in the file) |
| SAM 3D Body (inference code for the appearance-first body reconstruction) | `third_party/sam_3d_body/` | SAM License (in that folder; covers the code and the checkpoints) | [facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body) at commit `b5c765a0d89d789985e186d396315e7590887b94`, changed to run on any device and without PyTorch Lightning (each change is marked in the file) |
| Vertex positions of the MHR body model's rest body, and how they move to the drawn body (derived from the SAM 3D Body checkpoint) | `apps/web/public/body-look.bin` | SAM License (text in `third_party/sam_3d_body/`) | Made by `python -m backend.vision.evaluation body-look` |

T-DEED is optional: without it, or without its checkpoint, the pass scan runs on the ball path and the players' keypoints alone. It is in the website and the desktop app too; they are not public yet. The exception does not cover it, as its code is other people's, so it will be replaced by [AdaSpot](https://github.com/arturxe2/AdaSpot) (MIT) before they are.

SAM 3D Body is optional too: without it, or without access to its gated checkpoints, the 3D scene keeps its simple figures.

## In the desktop app's installer

| Component | Licence | Notes |
|---|---|---|
| Python 3.11, as its makers built and signed it (from NuGet), with pip and setuptools | PSF License; MIT | `python/LICENSE.txt` in the app's folder |
| Microsoft Visual C++ runtime (`msvcp140*.dll`, `vcruntime140*.dll`, `concrt140.dll`, `vccorlib140.dll`) | Microsoft's own: these files may be passed on with an app | PyTorch needs them, and a new Windows does not have them |
| Inno Setup, which the installer is made with | Inno Setup License | |

The packages below, and the models, are downloaded when the app is first started.

## Libraries (installed, not included)

The main ones are PyTorch and torchvision (BSD-style), rfdetr (Apache-2.0), Hugging Face transformers (Apache-2.0), timm (Apache-2.0, needed only for the T-DEED spotter), OpenCV (Apache-2.0), ONNX Runtime (MIT), with DirectML on Windows and with NVIDIA's CUDA libraries (their own licence) on Linux, PyAV (BSD-3-Clause), FastAPI (MIT), NumPy and SciPy (BSD-3-Clause), and on the web side React and three.js (MIT) and the Archivo typeface (SIL Open Font License 1.1). See each package's metadata for its exact terms.

## Models

| Model | Used for | Licence | Notes |
|---|---|---|---|
| RF-DETR Medium, COCO weights (Roboflow) | People detection; base of the role detectors | Apache-2.0 | |
| SynthPose ViTPose-B (`stanfordmimi/synthpose-vitpose-base-hf`) | Body keypoints for pass detection; ground positions can use it too | Apache-2.0 | |
| RTMPose-l and RTMPose-x, Halpe-26 (OpenMMLab, ONNX exports) | Body landmarks and ground positions (default: RTMPose-l) | Apache-2.0 | Downloaded on first use from the `Tau-J/RTMPose` mirror of OpenMMLab's releases |
| RTMW-x, SynthPose ViTPose-H, ViTPose++-H (`usyd-community/vitpose-plus-huge`) | Body landmarks, selectable; compared in docs/experiments/pose-2d.md | Apache-2.0 | |
| DINOv2-small (`facebook/dinov2-small`) | Appearance features for tracking | Apache-2.0 | |
| SAM 3D Body, DINOv3-H+ and ViT-H (`facebook/sam-3d-body-dinov3`, `facebook/sam-3d-body-vith`), with the Momentum Human Rig (MHR) body model | 3D body meshes (appearance-first reconstruction) | SAM License | Gated on Hugging Face; downloaded on first use. Custom licence, not OSI-approved: redistribution must carry it, and some uses are forbidden. The DINOv3 backbone's code is fetched from `facebookresearch/dinov3` (DINOv3 License) through `torch.hub` |
| T-DEED `SoccerNetBall_challenge1` | Ball-action spotting in the pass scan | Not stated by the authors | Published by the T-DEED authors; trained on SoccerNet Ball Action Spotting data |
| Role detector, ball detector, ReID head, pitch-marking network | Trained by this project | | Trained on SoccerNet data (Game State Reconstruction, camera calibration) |

SoccerNet's videos and some of its datasets are provided under SoccerNet's own terms (some behind a non-disclosure agreement). Models trained on them, including the T-DEED checkpoint and this project's own trained models, may be subject to those terms.

COCO-WholeBody's annotations (CC BY-NC 4.0, research only) are used locally to evaluate the pose models; they are not included or trained on. The [3D Shot Posture dataset](https://github.com/calvinyeungck/3D-Shot-Posture-Dataset) (3DSP, Apache-2.0; crops of SoccerNet broadcast footage) is likewise used locally to evaluate them, and is not included or trained on.
