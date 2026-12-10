# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Latency of the ViT alone: timm's DINOv2, the ViT of EoDT up to D5, against RF-DETR's DINOv2 class (audit, D.13a).

Since D5 EoDT has RF-DETR's class too; this script keeps the measurement of the audit reproducible. The two ViTs have
the configuration of the experiment YAML files of the benchmark: DINOv2 with 4 registers, 576 px, patch 16, no
windows, pretrained weights, eval, no gradients. Both return the same thing, the patch tokens of the last block after
DINOv2's final LayerNorm as a ``[1, C, 36, 36]`` map:

- ``timm``: timm's DINOv2 built as EoDT built it up to D5 (``timm.create_model`` with the backbone name, resolution
  and patch size of an EoDT YAML), all the blocks with ``forward_features``, then the patch tokens reshaped;
- ``rfdetr``: RF-DETR's ``DinoV2`` of a baseline YAML without projector (one exported stage, the last block,
  ``num_windows: 1``), which already returns that map.

The latency is measured with ``measure_latency`` and the images of ``val_images``, that is with the protocol of a YAML
file of ``configs/benchmark/``, exactly as the whole models. Nothing of the models is changed. On a GPU node, from the
code folder (``scripts/leonardo/audit_debug.sh vit`` runs the six cases)::

    python scripts/eodt/vit_latency.py configs/benchmark/a100_cudagraphs.yaml --size large --impl timm \
        --output <job>/vit_large_timm.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import timm
import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from rfdetr.models.eodt import load_configs
from rfdetr.models.eodt.benchmark import (
    build_inference_model,
    environment_info,
    load_benchmark_config,
    measure_latency,
    val_images,
)

# the YAML files the ViT is taken from: EoDT selection (timm) and the baseline without projector (RF-DETR's class),
# both with DINOv2 with 4 registers at 576 px and patch 16, without windows
YAMLS = {
    ("small", "timm"): "configs/eodt/eodt_vits_576_l2-3_selection.yaml",
    ("base", "timm"): "configs/eodt/eodt_vitb_576_l2-3_selection.yaml",
    ("large", "timm"): "configs/eodt/eodt_vitl_576_l2-4_selection.yaml",
    ("small", "rfdetr"): "configs/baseline/baseline_medium_nowin_noproj.yaml",
    ("base", "rfdetr"): "configs/baseline/baseline_vitb_576_2xldec_nowin_noproj.yaml",
    ("large", "rfdetr"): "configs/baseline/baseline_vitl_576_2xldec_nowin_noproj_lrcd1.yaml",
}


class TimmViT(nn.Module):
    """timm's DINOv2, returning the patch map of the last block as RF-DETR's ``DinoV2`` does."""

    def __init__(self, vit: nn.Module) -> None:
        super().__init__()
        self.vit = vit

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Patch tokens after the final norm, ``[B, C, H, W]``; returned twice for ``measure_latency`` (see below)."""
        tokens = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens :]
        height, width = self.vit.patch_embed.grid_size
        features = tokens.reshape(x.shape[0], height, width, -1).permute(0, 3, 1, 2).contiguous()
        # measure_latency compares (boxes, logits) with its eager fp32 reference: the map stands for both
        return features, features


class RFDETRViT(nn.Module):
    """RF-DETR's ``DinoV2`` (exported) with one stage, the last block, after DINOv2's final LayerNorm."""

    def __init__(self, dinov2: nn.Module) -> None:
        super().__init__()
        self.dinov2 = dinov2

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Patch map of the last block, ``[B, C, H, W]``, returned twice as in :class:`TimmViT`."""
        features = self.dinov2(x)[-1]
        return features, features


def build_vit(size: str, impl: str) -> tuple[nn.Module, Any, str]:
    """Build the ViT of one case from its YAML file.

    timm's ViT is built as EoDT built it up to D5; RF-DETR's is taken from the model of the baseline, built as the
    benchmark builds it (``build_inference_model``).

    Returns:
        The ViT, the model configuration of the YAML file (for the images) and a description of its attention.
    """
    yaml = YAMLS[(size, impl)]
    if impl == "timm":
        model_config = load_configs(yaml)[0]
        resolution = model_config.resolution
        timm_vit = timm.create_model(
            model_config.backbone_name,
            pretrained=True,
            img_size=(resolution, resolution),
            patch_size=model_config.patch_size,
            num_classes=0,
        ).requires_grad_(False)
        attention = "sdpa" if timm_vit.blocks[0].attn.fused_attn else "eager"
        vit = TimmViT(timm_vit)
    else:
        model, model_config = build_inference_model(model_yaml=yaml)
        encoder = model.backbone[0].encoder  # DinoV2, already exported with the model
        if encoder.encoder.config.num_windows != 1 or encoder.encoder.config.out_features != [
            f"stage{encoder.encoder.config.num_hidden_layers}"
        ]:
            raise ValueError(f"{yaml}: expected no windows and only the last block exported")
        attention = encoder.encoder.config._attn_implementation
        vit = RFDETRViT(encoder)
    return vit.eval(), model_config, attention


def total_macs(model: nn.Module, resolution: int, device: str) -> int:
    """MACs of one forward (FLOPs / 2), with the math backend of SDPA as ``benchmark.count_macs``."""
    image = torch.zeros(1, 3, resolution, resolution, device=device)
    with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]), FlopCounterMode(display=False) as counter:
        model(image)
    return counter.get_total_flops() // 2


def main() -> None:
    """Measure one ViT and write its record as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("protocol", type=Path, help="YAML file of configs/benchmark/")
    parser.add_argument("--size", choices=["small", "base", "large"], required=True)
    parser.add_argument("--impl", choices=["timm", "rfdetr"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_benchmark_config(args.protocol)
    vit, model_config, attention = build_vit(args.size, args.impl)
    vit.to(config.device)
    record = {
        "model": {
            "name": f"vit_{args.size}_{args.impl}",
            "yaml": YAMLS[(args.size, args.impl)],
            "resolution": model_config.resolution,
            "patch_size": model_config.patch_size,
            "attention": attention,
        },
        "protocol": config.model_dump(),
        "params": sum(parameter.numel() for parameter in vit.parameters()),
        "macs": total_macs(vit, model_config.resolution, config.device),
        **measure_latency(vit, val_images(config, model_config), config),
        "environment": environment_info(config.device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    latency = record["latency_ms"]
    print(
        f"{record['model']['name']}: {latency['mean']:.3f} ms (median {latency['median']:.3f}, std {latency['std']:.3f})"
        f", compiled {record['compiled']}, amp {record['amp_dtype']}, attention {attention}, "
        f"cudagraph_skips {record['cudagraph_skips']}, {record['macs'] / 1e9:.2f} GMAC, "
        f"{record['params'] / 1e6:.2f} M parameters -> {args.output}"
    )
    print(f"  max_abs_diff_from_eager_fp32: {json.dumps(record['max_abs_diff_from_eager_fp32'])}")


if __name__ == "__main__":
    main()
