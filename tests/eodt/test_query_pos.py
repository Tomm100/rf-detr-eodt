# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""``query_pos`` in every L2 block, as in RF-DETR's decoder (D1 of the audit of 07/12/2026).

In RF-DETR ``query_pos = ref_point_head(sine(reference))`` is computed once and added in every decoder layer to the
inputs of Q and K of the queries (``with_pos_embed``), never to V nor to the residual. In EoDT the L2 blocks are
DINOv2 blocks (pre-norm): ``query_pos`` is added to the output of ``norm1`` of the query tokens, the tensor that the Q
and K projections read; V reads ``norm1`` without it, and the query token that enters L2 is ``query_feat`` only.

Covers:
- The L2 blocks are ``L2Block``, the L1 blocks RF-DETR's block; with ``query_pos`` zero or ``None`` an ``L2Block``
  gives exactly the DINOv2 block of RF-DETR, in fp32 and under bf16 autocast, in training and in evaluation.
- With ``selection``, in every L2 block: Q and K read ``norm1 + query_pos`` on the query tokens and ``norm1`` on the
  other tokens, V reads ``norm1`` on every token; ``query_pos`` is computed once and is the same in every block.
- The query tokens that enter the first L2 block are ``query_feat``, without ``query_pos``.
- The block computes ``x + ls1(attn(Q, K with the position, V without))`` and then the MLP, as the attention
  written out by hand: the residual has no position.
- ``learned`` has no ``query_pos``: its outputs are those of the DINOv2 blocks of RF-DETR.
- MACs per component unchanged for the six EoDT models (S without marker, B and L with ``gpu``): the projections of
  Q and K read a tensor of the same shape as before.
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersLayer
from rfdetr.models.eodt import EoDT, EoDTBackbone
from rfdetr.models.eodt import backbone as eodt_backbone
from rfdetr.models.eodt.benchmark import build_inference_model, count_macs

VITS = "vit_small_patch14_reg4_dinov2"
RESOLUTION = 224  # 14 x 14 grid keeps the CPU tests fast
NUM_QUERIES = 10
NUM_L2_BLOCKS = 3
EMBED_DIM = 384
NUM_VIT_TOKENS = 5 + (RESOLUTION // 16) ** 2  # CLS, 4 registers and the patches
CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "eodt"

# count_macs at commit ad16dd91, before D1
MACS_BEFORE_D1 = {
    "eodt_vits_576_l2-3_selection": {
        "total": 47762053632,
        "vit_l1": 32800211712,
        "vit_l2": 14404389120,
        "first_stage": 458035200,
        "heads": 99417600,
        "other": 0,
    },
    "eodt_vits_576_l2-3_learned": {
        "total": 47304018432,
        "vit_l1": 32800211712,
        "vit_l2": 14404389120,
        "first_stage": 0,
        "heads": 99417600,
        "other": 0,
    },
    "eodt_vitb_576_l2-3_selection": {
        "total": 154960671744,
        "vit_l1": 107037918720,
        "vit_l2": 45806326272,
        "first_stage": 1740644352,
        "heads": 375782400,
        "other": 0,
    },
    "eodt_vitb_576_l2-3_learned": {
        "total": 153220027392,
        "vit_l1": 107037918720,
        "vit_l2": 45806326272,
        "first_stage": 0,
        "heads": 375782400,
        "other": 0,
    },
    "eodt_vitl_576_l2-4_selection": {
        "total": 503046377472,
        "vit_l1": 397755523072,
        "vit_l2": 101578711040,
        "first_stage": 3053813760,
        "heads": 658329600,
        "other": 0,
    },
    "eodt_vitl_576_l2-4_learned": {
        "total": 499992563712,
        "vit_l1": 397755523072,
        "vit_l2": 101578711040,
        "first_stage": 0,
        "heads": 658329600,
        "other": 0,
    },
}


def _backbone() -> EoDTBackbone:
    """ViT-S backbone with the pretrained DINOv2 and 3 L2 blocks."""
    return EoDTBackbone(VITS, RESOLUTION, 16, NUM_L2_BLOCKS, pretrained=True)


def _model(query_mode: str) -> EoDT:
    """ViT-S EoDT with 10 queries; with selection, offsets and box head not zero, so that every query differs."""
    torch.manual_seed(0)
    model = EoDT(_backbone(), NUM_QUERIES, 91, query_mode=query_mode)
    nn.init.normal_(model.bbox_embed.layers[-1].weight, std=0.01)
    if query_mode == "selection":
        nn.init.normal_(model.refpoint_embed.weight, std=0.1)
    return model.eval()


def _images() -> Tensor:
    """Return a fixed batch of random images."""
    return torch.randn(2, 3, RESOLUTION, RESOLUTION, generator=torch.Generator().manual_seed(1))


def _tokens(seed: int) -> Tensor:
    """A random sequence ``[queries, CLS, registers, patches]`` as it enters an L2 block."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, NUM_QUERIES + NUM_VIT_TOKENS, EMBED_DIM, generator=generator)


def _flatten(out: Any, prefix: str = "") -> dict[str, Tensor]:
    """Every tensor of a nested output, by its path."""
    if isinstance(out, dict):
        return {key: value for name, item in out.items() for key, value in _flatten(item, f"{prefix}{name}.").items()}
    if isinstance(out, (list, tuple)):
        return {key: value for i, item in enumerate(out) for key, value in _flatten(item, f"{prefix}{i}.").items()}
    return {prefix.rstrip("."): out}


def _store(record: dict[str, Tensor], name: str, which: str) -> Callable[[nn.Module, tuple[Tensor], Tensor], None]:
    """A forward hook that stores the input or the output of a module in ``record[name]``."""

    def hook(module: nn.Module, args: tuple[Tensor], output: Tensor) -> None:
        record[name] = args[0] if which == "input" else output

    return hook


def _reference_block(layer: nn.Module, x: Tensor, query_pos: Tensor) -> Tensor:
    """The L2 block with ``query_pos``, with the attention written out: position on Q and K of the queries only."""
    batch_size, num_tokens, dim = x.shape
    attention = layer.attention.attention
    num_heads = attention.num_attention_heads

    def heads(t: Tensor) -> Tensor:
        return t.view(batch_size, num_tokens, num_heads, dim // num_heads).transpose(1, 2)

    normed = F.layer_norm(x, (dim,), layer.norm1.weight, layer.norm1.bias, layer.norm1.eps)
    position = torch.cat((query_pos, torch.zeros_like(x[:, query_pos.shape[1] :])), dim=1)
    query = heads(F.linear(normed + position, attention.query.weight, attention.query.bias))
    key = heads(F.linear(normed + position, attention.key.weight, attention.key.bias))
    value = heads(F.linear(normed, attention.value.weight, attention.value.bias))
    weights = torch.softmax(query @ key.transpose(-1, -2) / math.sqrt(dim // num_heads), dim=-1)
    context = (weights @ value).transpose(1, 2).reshape(batch_size, num_tokens, dim)
    dense = layer.attention.output.dense
    x = x + layer.layer_scale1.lambda1 * F.linear(context, dense.weight, dense.bias)
    normed = F.layer_norm(x, (dim,), layer.norm2.weight, layer.norm2.bias, layer.norm2.eps)
    return x + layer.layer_scale2.lambda1 * layer.mlp(normed)


@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_block_without_query_pos_is_dinov2(training: bool, autocast: bool) -> None:
    """The L2 blocks are ``L2Block``; with ``query_pos`` zero or ``None`` each is exactly RF-DETR's DINOv2 block."""
    backbone = _backbone().train(training)
    layers = backbone.vit.encoder.layer
    x = _tokens(seed=0)

    assert all(type(layer) is WindowedDinov2WithRegistersLayer for layer in layers[: backbone.num_l1_blocks])
    assert all(type(layer) is eodt_backbone.L2Block for layer in layers[backbone.num_l1_blocks :])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        for layer in layers[backbone.num_l1_blocks :]:
            expected = WindowedDinov2WithRegistersLayer.forward(layer, x)[0]
            assert torch.equal(layer(x, query_pos=torch.zeros(2, NUM_QUERIES, EMBED_DIM))[0], expected)
            assert torch.equal(layer(x)[0], expected)


def test_query_pos_only_on_q_and_k_of_queries() -> None:
    """In every L2 block Q and K read ``norm1 + query_pos`` on the queries, V reads ``norm1``; one ``query_pos``."""
    model = _model("selection")
    backbone = model.backbone
    records: list[dict[str, Tensor]] = [{} for _ in range(NUM_L2_BLOCKS)]
    positions = []
    hooks = [model.ref_point_head.register_forward_hook(lambda module, args, output: positions.append(output))]
    for record, layer in zip(records, backbone.vit.encoder.layer[backbone.num_l1_blocks :]):
        attention = layer.attention.attention
        for name, module in (("query", attention.query), ("key", attention.key), ("value", attention.value)):
            hooks.append(module.register_forward_hook(_store(record, name, "input")))
        hooks.append(layer.norm1.register_forward_hook(_store(record, "norm1", "output")))

    with torch.no_grad():
        try:
            model(_images())
        finally:
            for hook in hooks:
                hook.remove()

    (query_pos,) = positions  # computed once per forward
    assert query_pos.shape == (2, NUM_QUERIES, EMBED_DIM) and query_pos.abs().sum() > 0
    for i, record in enumerate(records):
        normed = record["norm1"]
        for name in ("query", "key"):
            assert torch.equal(record[name][:, :NUM_QUERIES], normed[:, :NUM_QUERIES] + query_pos), (i, name)
            assert torch.equal(record[name][:, NUM_QUERIES:], normed[:, NUM_QUERIES:]), (i, name)
        assert torch.equal(record["value"], normed), i


def test_query_token_at_l2_entry_is_content() -> None:
    """The query tokens that enter the first L2 block are ``query_feat``, without ``query_pos``."""
    model = _model("selection")
    backbone = model.backbone
    inputs = []
    first_l2 = backbone.vit.encoder.layer[backbone.num_l1_blocks]
    hook = first_l2.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    x = _images()

    with torch.no_grad():
        try:
            model(x)
        finally:
            hook.remove()
        l1_tokens = backbone.forward_l1(x)

    (sequence,) = inputs
    assert torch.equal(sequence[:, :NUM_QUERIES], model.query_feat.weight[None].expand(2, -1, -1))
    assert torch.equal(sequence[:, NUM_QUERIES:], l1_tokens)


def test_block_matches_written_out_attention() -> None:
    """The block with ``query_pos`` is the attention written out by hand: no position on V nor on the residual."""
    layer = _backbone().vit.encoder.layer[-1].eval()
    x = _tokens(seed=0)
    query_pos = torch.randn(2, NUM_QUERIES, EMBED_DIM, generator=torch.Generator().manual_seed(2))

    with torch.no_grad():
        out = layer(x, query_pos=query_pos)[0]
        expected = _reference_block(layer, x, query_pos)
        without_position = layer(x)[0]

    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)
    assert not torch.allclose(out[:, :NUM_QUERIES], without_position[:, :NUM_QUERIES])  # the position is used


def test_learned_has_no_query_pos(monkeypatch: pytest.MonkeyPatch) -> None:
    """With learned queries every L2 block runs the DINOv2 block of RF-DETR: the outputs of before D1."""
    model = _model("learned")

    with torch.no_grad():
        out = _flatten(model(_images()))

        def dinov2_forward(self: nn.Module, hidden_states: Tensor, *args: Any, query_pos: Tensor | None = None) -> Any:
            assert query_pos is None
            return WindowedDinov2WithRegistersLayer.forward(self, hidden_states, *args)

        monkeypatch.setattr(eodt_backbone.L2Block, "forward", dinov2_forward)
        expected = _flatten(model(_images()))

    assert not hasattr(model, "ref_point_head")
    assert out.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(out[name], value), name


@pytest.mark.parametrize(
    "name",
    [
        "eodt_vits_576_l2-3_selection",
        "eodt_vits_576_l2-3_learned",
        *(
            pytest.param(name, marks=pytest.mark.gpu)
            for name in (
                "eodt_vitb_576_l2-3_selection",
                "eodt_vitb_576_l2-3_learned",
                "eodt_vitl_576_l2-4_selection",
                "eodt_vitl_576_l2-4_learned",
            )
        ),
    ],
)
def test_macs_unchanged(name: str) -> None:
    """``query_pos`` in every block adds no MACs: the MACs per component are those before D1."""
    torch.manual_seed(0)
    model, model_config = build_inference_model(model_yaml=CONFIGS / f"{name}.yaml")

    assert count_macs(model, model_config.resolution) == MACS_BEFORE_D1[name]
