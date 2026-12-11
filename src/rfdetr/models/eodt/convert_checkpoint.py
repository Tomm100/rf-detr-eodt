# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Conversion of the checkpoints of EoDT trained before D5 (timm's ViT) to RF-DETR's DINOv2 class.

Up to D5 of the audit of 07/12/2026 the ViT of EoDT was timm's DINOv2; now it is RF-DETR's class of the baselines.
The weights are the same, with other names and two differences of layout:

- timm computes query, key and value with one ``qkv`` Linear, RF-DETR's class with three: their weights and biases are
  the three thirds of ``qkv``;
- timm adds the position of CLS to the CLS token and keeps positions for the patches only; RF-DETR's class keeps a
  position for CLS. After training only their sum is known, so the CLS token stays as it is and its position is zero:
  CLS + 0 is exactly timm's CLS, and the outputs do not change (up to fp32 rounding, from the three products).

``mask_token`` of DINOv2's masked image modeling, which timm does not have and the detector does not use, is zero, its
value in the DINOv2 checkpoint.

A converted ``selection`` checkpoint gives the outputs of its training only with the code of EoDT up to commit
ad16dd91. From D1 (``query_pos`` added in every L2 block to the inputs of Q and K of the queries, not once to the query
token) it loads strictly but computes something else: the old ``selection`` runs are evaluated at commit ad16dd91.
``learned`` has no ``query_pos`` and is not affected.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from rfdetr.models.eodt.backbone import EoDTBackbone
from rfdetr.models.eodt.config import EoDTConfig
from rfdetr.models.eodt.model import EoDT
from rfdetr.utilities.io import _safe_torch_load

#: Prefix of the ViT in the state dict of EoDT.
VIT_PREFIX = "backbone.vit."

# timm name -> name in RF-DETR's class, both after VIT_PREFIX; positions and qkv are handled apart
_RENAMES = [
    (r"^cls_token$", "embeddings.cls_token"),
    (r"^reg_token$", "embeddings.register_tokens"),
    (r"^patch_embed\.proj\.(weight|bias)$", r"embeddings.patch_embeddings.projection.\1"),
    (r"^blocks\.(\d+)\.attn\.proj\.(weight|bias)$", r"encoder.layer.\1.attention.output.dense.\2"),
    (r"^blocks\.(\d+)\.ls([12])\.gamma$", r"encoder.layer.\1.layer_scale\2.lambda1"),
    (r"^blocks\.(\d+)\.(norm1|norm2|mlp\.fc1|mlp\.fc2)\.(weight|bias)$", r"encoder.layer.\1.\2.\3"),
    (r"^norm\.(weight|bias)$", r"layernorm.\1"),
]
_QKV = re.compile(r"^blocks\.(\d+)\.attn\.qkv\.(weight|bias)$")


def convert_state_dict(state_dict: dict[str, Any], prefix: str = VIT_PREFIX) -> dict[str, Any]:
    """Convert the ViT of a state dict of EoDT from timm's names and layout to RF-DETR's DINOv2 class.

    Args:
        state_dict: State dict of EoDT trained before D5, or one that holds it under a prefix.
        prefix: Prefix of the ViT tensors: ``backbone.vit.`` in the model, ``model.backbone.vit.`` in the Lightning
            ``state_dict``, ``module.model.backbone.vit.`` in the EMA.

    Returns:
        A new state dict: the ViT tensors converted, every other entry unchanged (the same objects).

    Raises:
        ValueError: If the state dict is already converted, or has a ViT tensor that timm's DINOv2 does not have.
    """
    if f"{prefix}embeddings.cls_token" in state_dict:
        raise ValueError(f"the state dict is already converted: it has {prefix}embeddings.cls_token")
    converted = {}
    for name, value in state_dict.items():
        if not name.startswith(prefix):
            converted[name] = value
            continue
        vit_name = name.removeprefix(prefix)
        if vit_name == "pos_embed":  # [1, H * W, D]: the patches only
            dim = value.shape[-1]
            converted[f"{prefix}embeddings.position_embeddings"] = torch.cat((value.new_zeros(1, 1, dim), value), 1)
            converted[f"{prefix}embeddings.mask_token"] = value.new_zeros(1, dim)
        elif match := _QKV.match(vit_name):
            block, kind = match.groups()
            for projection, third in zip(("query", "key", "value"), value.chunk(3, dim=0), strict=True):
                converted[f"{prefix}encoder.layer.{block}.attention.attention.{projection}.{kind}"] = third
        else:
            for pattern, replacement in _RENAMES:
                new_name, matched = re.subn(pattern, replacement, vit_name)
                if matched:
                    converted[prefix + new_name] = value
                    break
            else:
                raise ValueError(f"{name}: no counterpart in RF-DETR's DINOv2 class")
    return converted


def convert_checkpoint(source: str | Path, destination: str | Path) -> None:
    """Convert a weight file of EoDT trained before D5 and write it to a new file.

    The file is one that RF-DETR's ``BestModelCallback`` writes (``last_ema.pth``, ``last.pth``,
    ``checkpoint_best_*.pth``). Its three copies of the weights are converted: ``model``, the Lightning
    ``state_dict`` and the EMA of ``RFDETREMACallback``; everything else is kept. Before writing, the converted
    ``model`` is loaded strictly into an EoDT built from the ``model_config`` of the file.

    Args:
        source: The file to convert; it is not changed.
        destination: The converted file, which must not exist.

    Raises:
        FileExistsError: If ``destination`` exists.
        ValueError: If the file has optimizer state (a ``.ckpt`` to resume training, whose list of parameters the
            conversion changes), has no ``model_config``, or its weights cannot be converted (see
            :func:`convert_state_dict`).
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} exists: it is not overwritten")
    checkpoint = _safe_torch_load(source)
    if checkpoint.get("optimizer_states"):
        raise ValueError(
            f"{source} has optimizer state: only the weight files (.pth) are converted, not the .ckpt files to resume "
            "training, whose parameters change (qkv split in three, mask_token added)"
        )
    if "model_config" not in checkpoint:
        raise ValueError(f"{source} has no model_config: the converted weights could not be checked")
    checkpoint["model"] = convert_state_dict(checkpoint["model"])
    if "state_dict" in checkpoint:
        checkpoint["state_dict"] = convert_state_dict(checkpoint["state_dict"], f"model.{VIT_PREFIX}")
    ema = checkpoint.get("callbacks", {}).get("RFDETREMACallback", {})
    if "average_model_state_dict" in ema:
        ema["average_model_state_dict"] = convert_state_dict(
            ema["average_model_state_dict"], f"module.model.{VIT_PREFIX}"
        )

    config = EoDTConfig(**checkpoint["model_config"])
    backbone = EoDTBackbone(
        config.backbone_name, config.resolution, config.patch_size, config.num_l2_blocks, pretrained=False
    )
    model = EoDT(backbone, config.num_queries, config.num_classes + 1, query_mode=config.query_mode)
    model.load_state_dict(checkpoint["model"], strict=True)
    torch.save(checkpoint, destination)
