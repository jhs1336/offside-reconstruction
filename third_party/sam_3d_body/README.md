# SAM 3D Body (vendored, inference only)

The model code of **SAM 3D Body** (Meta), a promptable model that recovers a full 3D human mesh from one image: the body, feet and hands of the Momentum Human Rig (MHR). It can be guided by 2D keypoints and a mask.

- **Upstream:** <https://github.com/facebookresearch/sam-3d-body>, commit `b5c765a0d89d789985e186d396315e7590887b94`.
- **Licence:** the SAM License ([LICENSE](LICENSE)), which covers both the code and the checkpoints. It allows use, modification and redistribution (under the same licence, with a copy of it), and forbids some uses (military, weapons and others listed in it).

**What is here:** only what inference needs: the package's `build_models.py`, `sam_3d_body_estimator.py`, `data/transforms`, `data/utils/prepare_batch.py`, `metadata/mhr70.py`, `models/` and `utils/`. Training, datasets, the demo, the notebook, the visualisation and the optional detector, segmenter and field-of-view estimator are left out: the project gives the boxes, masks, keypoints and camera itself.

**Changes from upstream:** to run on any PyTorch device (Intel XPU, CUDA, CPU), without PyTorch Lightning, and to import as a package. Each changed file says what changed at its top, and each changed line is marked `# offside-reconstruction:`:

- every file: relative imports;
- `sam_3d_body_estimator.py`: the batch moves to the model's device instead of `"cuda"`; image paths are read with OpenCV;
- `models/meta_arch/sam3d_body.py`: the ray grid, the hand batches and two index tensors are created on the input's device instead of with `.cuda()`;
- `models/heads/mhr_head.py`: the TorchScript MHR model is loaded on the CPU and moves with the model;
- `models/backbones/dinov3.py`: the DINOv3 backbone is built by the DINOv3 repository's own backbone module, taken from the `torch.hub` cache, instead of through `torch.hub.load`. That runs the repository's `hubconf.py`, which also imports its segmentation, detection and text heads and their packages (`torchmetrics` and others);
- `models/meta_arch/base_lightning_module.py`: replaced by a plain `nn.Module` (Lightning was used only for training and logging);
- `utils/logging.py`, `utils/checkpoint.py`: no Lightning;
- `build_models.py`: `load_sam_3d_body_hf` passes the device on.

The rest is unchanged. To update, copy the same files from a newer upstream and apply the marked changes again.

**How it is used:** the project calls it only through `backend/vision/reconstruction/sam3d.py`. It is optional: the app runs without it, and removing this folder and that module removes it entirely.

**Checkpoints:** `facebook/sam-3d-body-dinov3` (DINOv3-H+ backbone, the default) or `facebook/sam-3d-body-vith` (ViT-H) on Hugging Face. Both are **gated**: request access on the model page with your Hugging Face account, then log in (`hf auth login`). The first use downloads them (2.1 GB or 1.7 GB, plus the 0.7 GB MHR model) to the Hugging Face cache. Both were trained with at most two keypoint clicks, and both take a mask prompt. The DINOv3 backbone's code (DINOv3 License) is fetched once from `facebookresearch/dinov3` on GitHub into the `torch.hub` cache; its weights come from the checkpoint. Needs the `body3d` extra.
