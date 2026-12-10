# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Pretrained DINOv2 weights for RF-DETR's DINOv2 class, resampled to its patch size as timm does (§8, point 4).

The loader of the baseline and, since D5 of the audit of 07/12/2026, of EoDT. EoDT and the baseline use DINOv2 with
registers; the upper bound of Table 7 (§10) uses DINOv2 without registers, as RF-DETR's published checkpoints.
"""

from __future__ import annotations

import math

from timm.layers import resample_abs_pos_embed, resample_patch_embed

from rfdetr.models.backbone.dinov2 import get_config
from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)

_PATCH_EMBED = "embeddings.patch_embeddings.projection.weight"
_POS_EMBED = "embeddings.position_embeddings"


def load_native_dinov2(size: str, *, registers: bool = True) -> WindowedDinov2WithRegistersBackbone:
    """Load the pretrained DINOv2 as RF-DETR does at patch 14, checking every key.

    The checkpoint is the one ``DinoV2.__init__`` loads at the native patch 14 and 37 x 37 grid, read with the same
    class and the configuration of RF-DETR's JSON file; without registers the configuration has no register token,
    as ``DinoV2.__init__`` sets it. ``scripts/leonardo/prepare_offline.sh`` calls this function to put the checkpoint
    in the cache of Leonardo.

    Args:
        size: DINOv2 size: ``"small"``, ``"base"`` or ``"large"``.
        registers: ``facebook/dinov2-with-registers-{size}`` with 4 registers (the baseline), or
            ``facebook/dinov2-{size}`` without (the upper bound of Table 7).

    Returns:
        The native model, with every weight from the checkpoint.

    Raises:
        RuntimeError: If the checkpoint lacks a weight of the native model, has one that it does not expect or one
            of another shape.
    """
    name = f"facebook/dinov2-with-registers-{size}" if registers else f"facebook/dinov2-{size}"
    config = get_config(size, use_registers=registers)
    if not registers:
        config["num_register_tokens"] = 0  # the JSON file has none, and the class would default to 4
    native_config = WindowedDinov2WithRegistersConfig(**config)
    native, info = WindowedDinov2WithRegistersBackbone.from_pretrained(
        name, config=native_config, output_loading_info=True
    )
    problems = {key: info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys") if info[key]}
    if problems:
        raise RuntimeError(f"{name} does not match RF-DETR's DINOv2 encoder: {problems}")
    return native


def load_pretrained_dinov2(encoder: WindowedDinov2WithRegistersBackbone, size: str) -> None:
    """Load the pretrained DINOv2 into RF-DETR's encoder, whatever its patch size, grid and registers.

    RF-DETR loads the Hugging Face weights only at the native patch 14 and 37 x 37 grid (``DinoV2.__init__``). The
    native model is loaded here in the same way (:func:`load_native_dinov2`), then the patch embedding and the
    positional embedding are resampled onto the patch size and the grid of ``encoder`` with the functions and
    arguments of timm's ``checkpoint_filter_fn``, which loaded the backbone of EoDT before D5: FlexiViT resize of the
    patch embedding, bicubic antialiased interpolation of the patch positions. The position of the CLS token and every
    other tensor are copied unchanged. The checkpoint with or without registers is the one of the encoder.

    Args:
        encoder: DINOv2 encoder built by RF-DETR (``Backbone.encoder.encoder``) or by ``EoDTBackbone``, with or
            without registers.
        size: DINOv2 size: ``"small"``, ``"base"`` or ``"large"``.

    Raises:
        RuntimeError: If the checkpoint does not match the native model (see :func:`load_native_dinov2`).
    """
    # both functions return the tensor unchanged when it already has the target size
    state_dict = load_native_dinov2(size, registers=encoder.config.num_register_tokens > 0).state_dict()
    target = encoder.state_dict()
    patch_size = list(target[_PATCH_EMBED].shape[-2:])
    state_dict[_PATCH_EMBED] = resample_patch_embed(
        state_dict[_PATCH_EMBED], patch_size, interpolation="bicubic", antialias=True
    )
    grid = math.isqrt(target[_POS_EMBED].shape[1] - 1)  # the position of the CLS token comes first
    state_dict[_POS_EMBED] = resample_abs_pos_embed(
        state_dict[_POS_EMBED], [grid, grid], num_prefix_tokens=1, interpolation="bicubic", antialias=True
    )
    encoder.load_state_dict(state_dict)
