# offside-reconstruction: changed from upstream: the backbone is built from the DINOv3 repository's backbone module, not its hubconf.py (which needs packages for heads not used here).
# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
from torch import nn


def _dinov3_builder(name):
    """# offside-reconstruction: ``dinov3.hub.backbones.<name>``, from the torch.hub cache
    (downloaded from GitHub once)."""
    import importlib
    import sys

    folder = torch.hub._get_cache_or_reload("facebookresearch/dinov3", force_reload=False, trust_repo=True,
                                            verbose=False)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return getattr(importlib.import_module("dinov3.hub.backbones"), name)


class Dinov3Backbone(nn.Module):
    def __init__(
        self, name="dinov2_vitb14", pretrained_weight=None, cfg=None, *args, **kwargs
    ):
        super().__init__()
        self.name = name
        self.cfg = cfg

        # offside-reconstruction: the backbone's own builder from the torch.hub copy of the
        # DINOv3 repository, instead of torch.hub.load: that runs the repository's
        # hubconf.py, which also imports its segmentation, detection and text
        # heads and their packages (torchmetrics, ...). The backbone needs torch alone.
        self.encoder = _dinov3_builder(self.name)(
            pretrained=False,
            drop_path=self.cfg.MODEL.BACKBONE.DROP_PATH_RATE,
        )
        self.patch_size = self.encoder.patch_size
        self.embed_dim = self.embed_dims = self.encoder.embed_dim

    def forward(self, x, extra_embed=None):
        """
        Encode a RGB image using a ViT-backbone
        Args:
            - x: torch.Tensor of shape [bs,3,w,h]
        Return:
            - y: torch.Tensor of shape [bs,k,d] - image in patchified mode
        """
        assert extra_embed is None, "Not Implemented Yet"

        y = self.encoder.get_intermediate_layers(x, n=1, reshape=True, norm=True)[-1]

        return y

    def get_layer_depth(self, param_name: str, prefix: str = "encoder."):
        """Get the layer-wise depth of a parameter.
        Args:
            param_name (str): The name of the parameter.
            prefix (str): The prefix for the parameter.
                Defaults to an empty string.
        Returns:
            Tuple[int, int]: The layer-wise depth and the num of layers.
        Note:
            The first depth is the stem module (``layer_depth=0``), and the
            last depth is the subsequent module (``layer_depth=num_layers-1``)
        """
        num_layers = self.encoder.n_blocks + 2

        if not param_name.startswith(prefix):
            # For subsequent module like head
            return num_layers - 1, num_layers

        param_name = param_name[len(prefix) :]

        if param_name in ("cls_token", "pos_embed", "storage_tokens"):
            layer_depth = 0
        elif param_name.startswith("patch_embed"):
            layer_depth = 0
        elif param_name.startswith("blocks"):
            layer_id = int(param_name.split(".")[1])
            layer_depth = layer_id + 1
        else:
            layer_depth = num_layers - 1

        return layer_depth, num_layers
