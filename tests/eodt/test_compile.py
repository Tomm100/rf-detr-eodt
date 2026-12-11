# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Compilation and attention kernel of EoDT with RF-DETR's DINOv2 class (D5 of the audit of 07/12/2026, §6).

The embedding of RF-DETR's class calls ``interpolate_pos_encoding``, which is ``@torch.compiler.disable``: with
``fullgraph`` it would be an error, and the baselines avoid it only after ``export()``. EoDT embeds the images without
it (``EoDTBackbone.embed``), so every forward compiles as one graph.

Covers:
- ``torch.compile`` with ``fullgraph=True`` captures the forward of ``learned`` and ``selection``, in training and in
  evaluation mode, and the forward of ``export()``, with exactly the eager outputs; a backward runs through the
  compiled training forward. The graph is captured with the ``eager`` backend: graph breaks are found when the graph
  is captured, and Inductor does not run on Windows (the benchmark compiles with Inductor on the A100).
- Every attention of the ViT goes through ``F.scaled_dot_product_attention`` with the conditions of the flash kernel:
  no mask, not causal, no dropout, query, key and value in bf16 under autocast, head dimension 64, last dimension
  contiguous; in the L2 blocks query, key and value all have the queries, also with ``query_pos`` on Q and K (D1).
- On a GPU with PyTorch's flash attention (sm >= 80) the forward runs with only the flash kernel allowed. Skipped on
  the PC (GTX 1650, sm75, which has no flash kernel).
"""

from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from rfdetr.models.eodt import EoDT, EoDTBackbone

VITS = "vit_small_patch14_reg4_dinov2"
RESOLUTION = 224  # 14 x 14 grid keeps the CPU tests fast
NUM_QUERIES = 10
NUM_L2_BLOCKS = 3
QUERY_MODES = ["learned", "selection"]
HAS_FLASH = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def _model(query_mode: str) -> EoDT:
    """Return a ViT-S EoDT with pretrained DINOv2, 10 queries and a box head that is not zero."""
    torch.manual_seed(0)
    model = EoDT(
        EoDTBackbone(VITS, RESOLUTION, 16, NUM_L2_BLOCKS, pretrained=True), NUM_QUERIES, 91, query_mode=query_mode
    )
    nn.init.normal_(model.bbox_embed.layers[-1].weight, std=0.01)  # zero with selection: boxes would not depend on hs
    return model


def _images(batch_size: int = 2) -> Tensor:
    """Return a fixed batch of random images."""
    return torch.randn(batch_size, 3, RESOLUTION, RESOLUTION, generator=torch.Generator().manual_seed(0))


def _flatten(out: Any, prefix: str = "") -> dict[str, Tensor]:
    """Every tensor of a nested output, by its path."""
    if isinstance(out, dict):
        return {key: value for name, item in out.items() for key, value in _flatten(item, f"{prefix}{name}.").items()}
    if isinstance(out, (list, tuple)):
        return {key: value for i, item in enumerate(out) for key, value in _flatten(item, f"{prefix}{i}.").items()}
    return {prefix.rstrip("."): out}


def _compile(model: nn.Module) -> nn.Module:
    """Capture the whole forward as one graph: a graph break is an error."""
    torch._dynamo.reset()
    return torch.compile(model, backend="eager", fullgraph=True, dynamic=False)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("query_mode", QUERY_MODES)
def test_forward_fullgraph(query_mode: str, training: bool) -> None:
    """The training forward compiles as one graph and gives exactly the eager outputs; the backward runs."""
    model = _model(query_mode).train(training)
    images = _images()

    expected = _flatten(model(images))
    compiled_out = _compile(model)(images)
    compiled = _flatten(compiled_out)
    loss = sum(value.float().sum() for value in compiled.values())
    loss.backward()
    torch._dynamo.reset()

    assert compiled.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(compiled[name], value), name
    assert ("enc_outputs" in compiled_out) == (query_mode == "selection")
    assert model.query_feat.weight.grad is not None and torch.isfinite(model.query_feat.weight.grad).all()


@pytest.mark.parametrize("query_mode", QUERY_MODES)
def test_export_fullgraph(query_mode: str) -> None:
    """After ``export()`` the inference forward compiles as one graph, with the boxes and logits of the last block."""
    model = _model(query_mode).eval()
    images = _images()

    with torch.no_grad():
        out = model(images)
        model.export()
        boxes, logits = model(images)
        compiled_boxes, compiled_logits = _compile(model)(images)
    torch._dynamo.reset()

    torch.testing.assert_close(boxes, out["pred_boxes"])
    torch.testing.assert_close(logits, out["pred_logits"])
    assert torch.equal(compiled_boxes, boxes)
    assert torch.equal(compiled_logits, logits)


@pytest.mark.parametrize("query_mode", QUERY_MODES)
def test_attention_meets_flash_conditions(query_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every attention is SDPA without mask, in bf16 under autocast, head dimension 64, last dimension contiguous."""
    calls = []
    sdpa = F.scaled_dot_product_attention

    def record(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        calls.append(
            {
                "tokens": {query.shape[-2], key.shape[-2], value.shape[-2]},
                "head_dim": query.shape[-1],
                "dtypes": {query.dtype, key.dtype, value.dtype},
                "last_stride": {query.stride(-1), key.stride(-1), value.stride(-1)},
                "mask": attn_mask,
                "dropout_p": dropout_p,
                "is_causal": is_causal,
            }
        )
        return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    model = _model(query_mode).train()
    vit_tokens = model.backbone.num_prefix_tokens + (RESOLUTION // 16) ** 2

    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(_images())

    expected_tokens = [{vit_tokens}] * 9 + [{NUM_QUERIES + vit_tokens}] * NUM_L2_BLOCKS
    assert [call["tokens"] for call in calls] == expected_tokens
    for i, call in enumerate(calls):
        assert call["dtypes"] == {torch.bfloat16}, i
        assert call["head_dim"] == 64 and call["last_stride"] == {1}, i
        assert call["mask"] is None and call["dropout_p"] == 0.0 and not call["is_causal"], i


@pytest.mark.skipif(not HAS_FLASH, reason="PyTorch's flash attention needs sm >= 80 (the PC has a GTX 1650, sm75)")
@pytest.mark.parametrize("query_mode", QUERY_MODES)
def test_flash_kernel_on_gpu(query_mode: str) -> None:
    """With only the flash kernel allowed the forward runs: no attention of EoDT needs another kernel."""
    model = _model(query_mode).cuda().eval()
    images = _images().cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = model(images)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            out = model(images)

    torch.testing.assert_close(out["pred_logits"], expected["pred_logits"])
