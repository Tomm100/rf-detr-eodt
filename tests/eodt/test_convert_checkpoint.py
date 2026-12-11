# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the conversion of the checkpoints of EoDT trained before D5 (timm's ViT) to RF-DETR's DINOv2 class.

The old EoDT is built on the old backbone (``tests/eodt/timm_reference.py``) with the pretrained DINOv2 and random
queries and heads, and saved in the layout of RF-DETR's ``BestModelCallback`` (``last_ema.pth``): the weights in
``model``, again in ``state_dict`` with the ``model.`` prefix and in the EMA of ``RFDETREMACallback`` with the
``module.model.`` prefix, no optimizer state. Both models run the current code of ``EoDT``, with ``query_pos`` in every
L2 block (D1): the test checks the conversion of the ViT. A ``selection`` checkpoint trained before D1 computes
something else with this code, and is evaluated at commit ad16dd91.

Covers:
- The converted checkpoint loads strictly into the new EoDT and gives the outputs of the old one within fp32 tolerance:
  logits and boxes of every L2 block, ``enc_outputs`` and the ``export()`` forward, with ``learned`` and ``selection``.
- The three copies of the weights are converted, and everything else in the file is kept.
- The tensors: the thirds of ``qkv`` become query, key and value; CLS keeps its token and gets a zero position, so
  CLS + position is timm's CLS exactly; ``mask_token`` is zero; the tensors outside the ViT are not touched.
- Rejected: a file with optimizer state (``last.ckpt``), a file already converted, an unknown tensor of the ViT, an
  existing output file.
"""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from rfdetr.models.eodt import EoDT, EoDTBackbone, EoDTConfig
from rfdetr.models.eodt.convert_checkpoint import convert_checkpoint, convert_state_dict
from tests.eodt.timm_reference import TimmEoDTBackbone

VITS = "vit_small_patch14_reg4_dinov2"
RESOLUTION = 224  # 14 x 14 grid keeps the CPU tests fast
NUM_QUERIES = 10
NUM_L2_BLOCKS = 3
QUERY_MODES = ["learned", "selection"]


def _config(query_mode: str) -> EoDTConfig:
    """The configuration of the small EoDT of these tests."""
    return EoDTConfig(
        num_l2_blocks=NUM_L2_BLOCKS, query_mode=query_mode, resolution=RESOLUTION, num_queries=NUM_QUERIES
    )


def _old_eodt(query_mode: str) -> EoDT:
    """EoDT before D5: timm's ViT with the pretrained DINOv2, random queries and heads, none of them zero."""
    torch.manual_seed(0)
    backbone = TimmEoDTBackbone(VITS, RESOLUTION, 16, NUM_L2_BLOCKS, pretrained=True)
    model = EoDT(backbone, NUM_QUERIES, 91, query_mode=query_mode)
    nn.init.normal_(model.bbox_embed.layers[-1].weight, std=0.01)  # zero with selection: boxes would not depend on hs
    if query_mode == "selection":
        nn.init.normal_(model.refpoint_embed.weight, std=0.1)
    return model.eval()


def _new_eodt(query_mode: str) -> EoDT:
    """EoDT on RF-DETR's DINOv2 class, without pretrained weights: they all come from the checkpoint."""
    backbone = EoDTBackbone(VITS, RESOLUTION, 16, NUM_L2_BLOCKS, pretrained=False)
    return EoDT(backbone, NUM_QUERIES, 91, query_mode=query_mode).eval()


def _payload(model: EoDT, query_mode: str) -> dict[str, Any]:
    """A checkpoint in the layout that ``BestModelCallback`` writes for ``last_ema.pth``."""
    state = model.state_dict()
    return {
        "model": state,
        "args": {"epochs": 12},
        "epoch": 11,
        "state_dict": {f"model.{name}": tensor for name, tensor in state.items()},
        "callbacks": {
            "RFDETREMACallback": {
                "latest_update_step": 7,
                "average_model_state_dict": {
                    "n_averaged": torch.tensor(7),
                    **{f"module.model.{name}": tensor for name, tensor in state.items()},
                },
            },
        },
        "optimizer_states": [],
        "lr_schedulers": [],
        "model_config": _config(query_mode).model_dump(),
    }


def _images() -> Tensor:
    """Return a fixed batch of random images."""
    return torch.randn(2, 3, RESOLUTION, RESOLUTION, generator=torch.Generator().manual_seed(1))


def _flatten(out: Any, prefix: str = "") -> dict[str, Tensor]:
    """Every tensor of a nested output, by its path."""
    if isinstance(out, dict):
        return {key: value for name, item in out.items() for key, value in _flatten(item, f"{prefix}{name}.").items()}
    if isinstance(out, (list, tuple)):
        return {key: value for i, item in enumerate(out) for key, value in _flatten(item, f"{prefix}{i}.").items()}
    return {prefix.rstrip("."): out}


@pytest.mark.parametrize("query_mode", QUERY_MODES)
def test_converted_checkpoint_gives_same_outputs(query_mode: str, tmp_path: Path) -> None:
    """The converted checkpoint loads strictly into the new EoDT and gives the outputs of the old one."""
    old = _old_eodt(query_mode)
    torch.save(_payload(old, query_mode), tmp_path / "last_ema.pth")

    convert_checkpoint(tmp_path / "last_ema.pth", tmp_path / "converted.pth")
    new = _new_eodt(query_mode)
    new.load_state_dict(torch.load(tmp_path / "converted.pth", weights_only=False)["model"], strict=True)
    images = _images()

    with torch.no_grad():
        expected = _flatten(old(images))
        out = _flatten(new(images))
        old.export()
        new.export()
        expected_export = old(images)
        out_export = new(images)

    assert out.keys() == expected.keys()
    assert any(name.startswith("aux_outputs") for name in out)
    assert any(name.startswith("enc_outputs") for name in out) == (query_mode == "selection")
    for name, value in expected.items():
        torch.testing.assert_close(out[name], value, msg=name)  # default fp32 tolerances
    for value, expected_value in zip(out_export, expected_export, strict=True):
        torch.testing.assert_close(value, expected_value)


def test_every_copy_converted_and_rest_kept(tmp_path: Path) -> None:
    """``model``, ``state_dict`` and the EMA hold the converted weights; everything else in the file is kept."""
    old = _old_eodt("selection")
    payload = _payload(old, "selection")
    torch.save(payload, tmp_path / "last_ema.pth")

    convert_checkpoint(tmp_path / "last_ema.pth", tmp_path / "converted.pth")
    converted = torch.load(tmp_path / "converted.pth", weights_only=False)
    model = converted["model"]
    ema = converted["callbacks"]["RFDETREMACallback"]["average_model_state_dict"]

    assert set(model) == set(_new_eodt("selection").state_dict())
    assert converted["state_dict"].keys() == {f"model.{name}" for name in model}
    assert ema.keys() == {"n_averaged", *(f"module.model.{name}" for name in model)}
    for name, tensor in model.items():
        assert torch.equal(converted["state_dict"][f"model.{name}"], tensor), name
        assert torch.equal(ema[f"module.model.{name}"], tensor), name
    for key in ("args", "epoch", "optimizer_states", "lr_schedulers", "model_config"):
        assert converted[key] == payload[key], key
    assert converted["callbacks"]["RFDETREMACallback"]["latest_update_step"] == 7
    assert torch.equal(ema["n_averaged"], torch.tensor(7))


def test_converted_tensors() -> None:
    """Query, key and value are the thirds of ``qkv``; CLS + its zero position is timm's CLS; ``mask_token`` is zero."""
    old = _old_eodt("learned").state_dict()
    new = convert_state_dict(old)
    dim = old["backbone.vit.cls_token"].shape[-1]

    for i, projection in enumerate(("query", "key", "value")):
        for kind in ("weight", "bias"):
            third = old[f"backbone.vit.blocks.5.attn.qkv.{kind}"][i * dim : (i + 1) * dim]
            assert torch.equal(new[f"backbone.vit.encoder.layer.5.attention.attention.{projection}.{kind}"], third)
    positions = new["backbone.vit.embeddings.position_embeddings"]
    assert positions.shape == (1, 1 + 14 * 14, dim)
    assert not positions[:, 0].any()
    assert torch.equal(positions[:, 1:], old["backbone.vit.pos_embed"])
    assert torch.equal(new["backbone.vit.embeddings.cls_token"] + positions[:, :1], old["backbone.vit.cls_token"])
    assert torch.equal(new["backbone.vit.embeddings.register_tokens"], old["backbone.vit.reg_token"])
    assert torch.equal(new["backbone.vit.embeddings.mask_token"], torch.zeros(1, dim))
    layer_scale = new["backbone.vit.encoder.layer.11.layer_scale2.lambda1"]
    assert torch.equal(layer_scale, old["backbone.vit.blocks.11.ls2.gamma"])
    assert torch.equal(new["backbone.vit.layernorm.weight"], old["backbone.vit.norm.weight"])
    for name in ("query_feat.weight", "class_embed.bias", "bbox_embed.layers.2.weight"):
        assert new[name] is old[name], name


def test_rejects_optimizer_state(tmp_path: Path) -> None:
    """A ``last.ckpt`` has the optimizer state, whose list of parameters the conversion would change."""
    payload = _payload(_old_eodt("learned"), "learned")
    payload["optimizer_states"] = [{"state": {}, "param_groups": []}]
    torch.save(payload, tmp_path / "last.ckpt")

    with pytest.raises(ValueError, match="optimizer"):
        convert_checkpoint(tmp_path / "last.ckpt", tmp_path / "converted.ckpt")
    assert not (tmp_path / "converted.ckpt").exists()


def test_rejects_converted_and_unknown() -> None:
    """A state dict already converted, or with a ViT tensor without a counterpart, is rejected."""
    old = _old_eodt("learned").state_dict()
    with pytest.raises(ValueError, match="already"):
        convert_state_dict(convert_state_dict(old))
    with pytest.raises(ValueError, match="backbone.vit.blocks.0.attn.q_bias"):
        convert_state_dict({**old, "backbone.vit.blocks.0.attn.q_bias": torch.zeros(3)})


def test_does_not_overwrite(tmp_path: Path) -> None:
    """An existing output file is never overwritten."""
    torch.save(_payload(_old_eodt("learned"), "learned"), tmp_path / "last_ema.pth")
    (tmp_path / "converted.pth").write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        convert_checkpoint(tmp_path / "last_ema.pth", tmp_path / "converted.pth")
    assert (tmp_path / "converted.pth").read_bytes() == b"keep"
