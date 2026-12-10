# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for rfdetr.models.eodt.backbone.EoDTBackbone (step 1 of EODT_SPEC.md §9; D5 and D6 of the 07/12/2026 audit).

The ViT of EoDT is the DINOv2 class of the baselines (``WindowedDinov2WithRegistersBackbone``, one window), loaded with
the loader of the baselines (``load_pretrained_dinov2``); ``test_baseline_backbone.py`` checks that weights and
features are exactly the baseline's.

Covers:
- The features equal those of timm's DINOv2, the ViT of EoDT up to D5, within fp32 tolerance (same weights; query,
  key and value with three products instead of one), at patch 16 and 576 px and at the native patch 14 and 518 px.
- The embedding of EoDT is RF-DETR's ``embeddings.forward`` bit for bit: positional embedding on CLS and patches, then
  the registers (D6), without ``interpolate_pos_encoding``.
- The class of the baselines with SDPA attention and one window.
- Patch grid ``R / 16 x R / 16``; CLS and 4 registers.
- Forward and backward on ViT-S, ViT-B and ViT-L (§3.6): a finite gradient on every parameter but ``mask_token``, which
  the detector does not use, as in the baseline.
- A resolution that is not a multiple of the patch size, and a backbone name without a DINOv2 checkpoint, are rejected.

ViT-B and ViT-L cases carry the ``gpu`` marker (slow on CPU): ``-m "not gpu"`` runs ViT-S only.
"""

import pytest
import timm
import torch

from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    Dinov2WithRegistersSdpaAttention,
    WindowedDinov2WithRegistersBackbone,
)
from rfdetr.models.eodt import EoDTBackbone

BACKBONES = [
    pytest.param("vit_small_patch14_reg4_dinov2", id="vits"),
    pytest.param("vit_base_patch14_reg4_dinov2", id="vitb", marks=pytest.mark.gpu),
    pytest.param("vit_large_patch14_reg4_dinov2", id="vitl", marks=pytest.mark.gpu),
]
VITS = "vit_small_patch14_reg4_dinov2"
# Irrelevant here: these tests run all blocks without queries.
NUM_L2_BLOCKS = 3
MASK_TOKEN = "vit.embeddings.mask_token"


@pytest.mark.parametrize("name", BACKBONES)
@pytest.mark.parametrize(("resolution", "patch_size"), [(576, 16), (518, 14)], ids=["576p16", "518p14"])
def test_same_features_as_timm(name: str, resolution: int, patch_size: int) -> None:
    """The output equals timm's ``forward_features`` with the same pretrained DINOv2, within fp32 tolerance.

    timm resamples the weights to the patch size with its ``checkpoint_filter_fn``, as EoDT did up to D5; at patch 14
    and 518 px the weights are the native ones.
    """
    backbone = EoDTBackbone(name, resolution, patch_size, NUM_L2_BLOCKS, pretrained=True).eval()
    reference_vit = timm.create_model(
        name, pretrained=True, img_size=(resolution, resolution), patch_size=patch_size, num_classes=0
    ).eval()
    x = torch.randn(1, 3, resolution, resolution, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        ours = backbone(x)
        reference = reference_vit.forward_features(x)

    assert ours.shape == reference.shape
    torch.testing.assert_close(ours, reference)  # default fp32 tolerances


def test_embed_is_rfdetr_embedding() -> None:
    """``embed`` is ``embeddings.forward`` of RF-DETR bit for bit, in training and in evaluation mode (D6).

    The order is CLS, registers, patches: the positional embedding goes on CLS and patches, and the registers are
    inserted after it, without a position.
    """
    backbone = EoDTBackbone(VITS, 576, 16, NUM_L2_BLOCKS, pretrained=True)
    x = torch.randn(2, 3, 576, 576, generator=torch.Generator().manual_seed(0))
    embeddings = backbone.vit.embeddings

    with torch.no_grad():
        for training in (True, False):
            backbone.train(training)
            torch.testing.assert_close(backbone.embed(x), embeddings(x), rtol=0, atol=0)
        tokens = backbone.embed(x)

    torch.testing.assert_close(tokens[:, 1:5], embeddings.register_tokens.expand(2, -1, -1), rtol=0, atol=0)
    cls = embeddings.cls_token[:, 0] + embeddings.position_embeddings[:, 0]
    torch.testing.assert_close(tokens[:, 0], cls.expand(2, -1), rtol=0, atol=0)


def test_rfdetr_dinov2_class() -> None:
    """The ViT is the DINOv2 class of the baselines, with SDPA attention in every block and one window."""
    backbone = EoDTBackbone(VITS, 576, 16, NUM_L2_BLOCKS, pretrained=False)

    assert type(backbone.vit) is WindowedDinov2WithRegistersBackbone
    assert backbone.vit.config._attn_implementation == "sdpa"
    assert all(type(layer.attention) is Dinov2WithRegistersSdpaAttention for layer in backbone.vit.encoder.layer)
    assert backbone.vit.config.num_windows == 1
    assert backbone.vit.config.window_block_indexes == []
    assert backbone.vit.config.patch_size == 16


@pytest.mark.parametrize("resolution", [576, 640])
def test_grid_shape(resolution: int) -> None:
    """The patch grid is R/16 x R/16 and the output has prefix + grid tokens."""
    backbone = EoDTBackbone(VITS, resolution, 16, NUM_L2_BLOCKS, pretrained=False).eval()
    grid = resolution // 16

    with torch.no_grad():
        out = backbone(torch.randn(2, 3, resolution, resolution))

    assert backbone.grid_size == (grid, grid)
    assert backbone.vit.embeddings.position_embeddings.shape == (1, 1 + grid * grid, backbone.embed_dim)
    assert out.shape == (2, backbone.num_prefix_tokens + grid * grid, backbone.embed_dim)


def test_registers() -> None:
    """The reg4 backbone has CLS and 4 registers before the patches."""
    backbone = EoDTBackbone(VITS, 224, 16, NUM_L2_BLOCKS, pretrained=False).eval()

    with torch.no_grad():
        out = backbone(torch.randn(1, 3, 224, 224))

    assert backbone.num_prefix_tokens == 5
    assert backbone.vit.embeddings.register_tokens.shape == (1, 4, backbone.embed_dim)
    assert out.shape[1] == 5 + 14 * 14


@pytest.mark.parametrize("name", BACKBONES)
def test_forward_backward(name: str) -> None:
    """Forward and backward give a finite loss and a finite gradient on every parameter but ``mask_token``."""
    resolution = 224  # small grid keeps ViT-L backward within CPU memory
    backbone = EoDTBackbone(name, resolution, 16, NUM_L2_BLOCKS, pretrained=True).train()

    loss = backbone(torch.randn(2, 3, resolution, resolution)).mean()
    loss.backward()

    assert torch.isfinite(loss)
    for param_name, param in backbone.named_parameters():
        if param_name == MASK_TOKEN:  # DINOv2's masked-image-modeling token: unused, as in the baseline
            assert param.grad is None
            continue
        assert param.grad is not None, param_name
        assert torch.isfinite(param.grad).all(), param_name


def test_resolution_not_divisible() -> None:
    """A resolution that is not a multiple of the patch size is rejected."""
    with pytest.raises(ValueError, match="divisible"):
        EoDTBackbone(VITS, 500, 16, NUM_L2_BLOCKS, pretrained=False)


@pytest.mark.parametrize("name", ["vit_small_patch14_dinov2", "vit_giant_patch14_reg4_dinov2", "dinov2_small"])
def test_unknown_backbone_name(name: str) -> None:
    """Only the three DINOv2 checkpoints with 4 registers of the YAML files are accepted."""
    with pytest.raises(ValueError, match="backbone_name"):
        EoDTBackbone(name, 224, 16, NUM_L2_BLOCKS, pretrained=False)
