# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Boxes of the ``learned`` queries in fp32 under autocast (D7 of the audit of 07/12/2026).

With ``learned`` the box is ``sigmoid(bbox_embed(hs))``. Under bf16 autocast the sigmoid in [0.5, 1) takes values
1/256 apart, a grid of about 2.5 px at 640 px, and a last Linear in bf16 would still leave a grid of about 1 px. So the
last layer of ``bbox_embed`` and the sigmoid run in fp32 outside autocast; the first two layers stay under autocast.
With ``selection`` the box is the fp32 reference plus a delta, as in RF-DETR, and stays in fp32 already.

The comparisons "as before" use ``_predict`` as it was at commit a435ac36 (:func:`_predict_before_d7`).

Covers:
- ``learned`` under autocast: final and aux boxes in fp32, logits still in bf16; the last layer gets an fp32 input and
  runs with autocast off, the first two run under autocast in bf16; the boxes are off the bf16 grid (before D7 they
  were bf16).
- ``learned`` without autocast: exactly the outputs of before.
- ``selection`` under autocast: exactly the outputs of before, boxes in fp32.
- ``export()`` and ``torch.compile`` with ``fullgraph`` under autocast: fp32 boxes, the eager outputs.
- Backward under autocast: a finite, non-zero gradient on the three layers of ``bbox_embed``.
"""

from typing import Any

import pytest
import torch
from torch import Tensor, nn

from rfdetr.models.eodt import EoDT, EoDTBackbone
from rfdetr.models.eodt.selection import reparam_boxes

VITS = "vit_small_patch14_reg4_dinov2"
RESOLUTION = 224  # 14 x 14 grid keeps the CPU tests fast
NUM_QUERIES = 10
NUM_L2_BLOCKS = 3


def _predict_before_d7(self: EoDT, hs: Tensor, reference: Tensor | None) -> tuple[Tensor, Tensor]:
    """``EoDT._predict`` up to commit a435ac36: the whole box MLP and the sigmoid under autocast."""
    outputs_class = self.class_embed(hs)
    if reference is None:
        return outputs_class, self.bbox_embed(hs).sigmoid()
    return outputs_class, reparam_boxes(self.bbox_embed(hs), reference)


def _model(query_mode: str) -> EoDT:
    """ViT-S EoDT with the pretrained DINOv2 and 10 queries; with selection, box head and offsets not zero."""
    torch.manual_seed(0)
    model = EoDT(
        EoDTBackbone(VITS, RESOLUTION, 16, NUM_L2_BLOCKS, pretrained=True), NUM_QUERIES, 91, query_mode=query_mode
    )
    if query_mode == "selection":  # zero at init: the boxes would not depend on the query states
        nn.init.normal_(model.bbox_embed.layers[-1].weight, std=0.01)
        nn.init.normal_(model.refpoint_embed.weight, std=0.1)
    return model.eval()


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


def _bf16() -> torch.autocast:
    """bf16 autocast on the CPU, as the training and the benchmark on the GPU."""
    return torch.autocast("cpu", dtype=torch.bfloat16)


def test_learned_boxes_fp32_under_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Final and aux boxes in fp32 off the bf16 grid; only the last box layer runs in fp32, with autocast off."""
    model = _model("learned")
    layers = []

    def record(module: nn.Module, args: tuple[Tensor], output: Tensor) -> None:
        layers.append({"input": args[0].dtype, "output": output.dtype, "autocast": torch.is_autocast_enabled("cpu")})

    hooks = [layer.register_forward_hook(record) for layer in model.bbox_embed.layers]
    with torch.no_grad(), _bf16():
        try:
            out = model(_images())
        finally:
            for hook in hooks:
                hook.remove()
    boxes = [out["pred_boxes"], *(aux["pred_boxes"] for aux in out["aux_outputs"])]

    assert [layer["output"] for layer in layers] == [torch.bfloat16, torch.bfloat16, torch.float32]
    assert [layer["autocast"] for layer in layers] == [True, True, False]
    assert layers[-1]["input"] == torch.float32
    assert out["pred_logits"].dtype == torch.bfloat16  # the class head is not touched
    for box in boxes:
        assert box.dtype == torch.float32
        assert ((box >= 0) & (box <= 1)).all()
    assert (out["pred_boxes"] != out["pred_boxes"].bfloat16().float()).any()  # finer than the bf16 grid

    monkeypatch.setattr(EoDT, "_predict", _predict_before_d7)
    with torch.no_grad(), _bf16():
        assert model(_images())["pred_boxes"].dtype == torch.bfloat16  # what D7 corrects


def test_learned_unchanged_without_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without autocast every output of learned is exactly the one of before."""
    model = _model("learned")

    with torch.no_grad():
        out = _flatten(model(_images()))
        monkeypatch.setattr(EoDT, "_predict", _predict_before_d7)
        before = _flatten(model(_images()))

    assert out.keys() == before.keys()
    for name, value in before.items():
        assert torch.equal(out[name], value), name


def test_selection_unchanged_under_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under autocast every output of selection is exactly the one of before, with the boxes in fp32."""
    model = _model("selection")

    with torch.no_grad(), _bf16():
        out = _flatten(model(_images()))
        monkeypatch.setattr(EoDT, "_predict", _predict_before_d7)
        before = _flatten(model(_images()))

    assert out.keys() == before.keys()
    assert any(name.startswith("enc_outputs") for name in out)
    for name, value in before.items():
        assert torch.equal(out[name], value), name
    assert out["pred_boxes"].dtype == torch.float32


def test_export_and_compile_under_autocast() -> None:
    """After ``export()`` the boxes are fp32 and those of the forward; the compiled graph has no break."""
    model = _model("learned")
    images = _images()

    with torch.no_grad(), _bf16():
        out = model(images)
        torch._dynamo.reset()
        compiled_out = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)(images)
        model.export()
        boxes, logits = model(images)
        torch._dynamo.reset()
        compiled_boxes, compiled_logits = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)(images)
    torch._dynamo.reset()

    assert boxes.dtype == compiled_boxes.dtype == torch.float32
    torch.testing.assert_close(boxes, out["pred_boxes"])
    torch.testing.assert_close(logits, out["pred_logits"])
    assert torch.equal(compiled_boxes, boxes)
    assert torch.equal(compiled_logits, logits)
    for name, value in _flatten(out).items():
        assert torch.equal(_flatten(compiled_out)[name], value), name


def test_backward_under_autocast() -> None:
    """The loss on the boxes reaches every layer of the box head, through the fp32 last layer."""
    model = _model("learned").train()

    with _bf16():
        out = model(_images())
        loss = sum(prediction["pred_boxes"].mean() for prediction in [out, *out["aux_outputs"]])
    loss.backward()

    for i, layer in enumerate(model.bbox_embed.layers):
        assert layer.weight.grad is not None and layer.weight.grad.dtype == torch.float32, i
        assert torch.isfinite(layer.weight.grad).all(), i
        assert layer.weight.grad.abs().sum() > 0, i
