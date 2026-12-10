# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
# Layer-wise learning rate and weight decay as in RF-DETR, models/backbone/backbone.py (get_named_param_lr_pairs)
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Optimizer parameter groups of EoDT, with the same learning rate and weight decay as the RF-DETR baseline.

The ViT of EoDT is RF-DETR's DINOv2 class, so every tensor has the name of the same tensor in the baseline (with
``backbone.vit.`` instead of ``backbone.0.encoder.encoder.``) and gets its value from RF-DETR's own functions.
"""

from __future__ import annotations

from typing import Any

from rfdetr.models.backbone.backbone import get_dinov2_lr_decay_rate, get_dinov2_weight_decay_rate
from rfdetr.models.eodt.model import EoDT


def build_eodt_param_dicts(args: Any, model: EoDT) -> list[dict[str, Any]]:
    """Build one single-parameter group per trainable parameter, as RF-DETR's ``_build_param_dicts``.

    ViT parameters get ``lr_encoder``, the layer-wise decay and ``lr_component_decay ** 2``, as the DINOv2 encoder of
    the baseline (``get_named_param_lr_pairs``): the embeddings are layer 0, block ``i`` is layer ``i + 1`` (the L2
    blocks included) and the final norm has no decay; no weight decay on embeddings, biases and norms. Queries and head
    get ``lr`` and the optimizer's weight decay, as LWDETR's queries and heads.

    Args:
        args: Namespace supplying ``lr``, ``lr_encoder``, ``lr_vit_layer_decay``, ``lr_component_decay`` and
            ``weight_decay``.
        model: The EoDT model whose parameters the optimizer will own.

    Returns:
        One group per trainable parameter, queries and head first, then the ViT, in the order of
        ``_build_param_dicts``.
    """
    # as out_feature_indexes[-1] + 1 of the baseline, whose last feature is the output of the last block
    num_layers = len(model.backbone.vit.encoder.layer) + 1
    other_param_dicts = []
    backbone_param_dicts = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            # same order of operations as get_named_param_lr_pairs, so the values match the baseline exactly
            lr = (
                args.lr_encoder
                * get_dinov2_lr_decay_rate(name, lr_decay_rate=args.lr_vit_layer_decay, num_layers=num_layers)
                * args.lr_component_decay**2
            )
            weight_decay = args.weight_decay * get_dinov2_weight_decay_rate(name)
            backbone_param_dicts.append({"params": param, "lr": lr, "weight_decay": weight_decay})
        else:
            other_param_dicts.append({"params": param, "lr": args.lr})
    return other_param_dicts + backbone_param_dicts
