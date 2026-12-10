# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Initialization of ``enc_output`` and ``ref_point_head`` (D2 of the audit of 07/12/2026).

RF-DETR initializes every weight matrix of its ``Transformer`` (decoder with ``ref_point_head``, ``enc_output``) with
xavier uniform, after the default initialization of the modules, and leaves biases and norms at their default
(``Transformer._reset_parameters``). EoDT does the same on its two modules of that kind, with ``selection`` only; heads,
queries and the blocks of the ViT keep their initialization.

Covers:
- The three weight matrices (``selection.enc_output`` and the two layers of ``ref_point_head``) follow xavier uniform:
  within its bound, beyond the bound of the default initialization, with its standard deviation and flat histogram.
- Xavier is applied to those three matrices only, and last: with it switched off, the model is the one built before D2
  (every tensor identical, those biases included). With ``learned`` nothing changes.
"""

import math
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from rfdetr.models.eodt import EoDT, EoDTConfig
from rfdetr.models.lwdetr import build_model_from_config

XAVIER_MATRICES = ["selection.enc_output.weight", "ref_point_head.layers.0.weight", "ref_point_head.layers.1.weight"]


def _build(query_mode: str) -> EoDT:
    """ViT-S EoDT with the pretrained DINOv2, built through RF-DETR's entry point with a fixed seed."""
    torch.manual_seed(0)
    return build_model_from_config(EoDTConfig(num_l2_blocks=3, query_mode=query_mode))


def _without_xavier(query_mode: str, monkeypatch: pytest.MonkeyPatch) -> tuple[EoDT, list[Tensor]]:
    """Build the model with ``xavier_uniform_`` switched off, recording the tensors it would initialize."""
    calls = []

    def record(tensor: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        calls.append(tensor)
        return tensor

    with monkeypatch.context() as patch:
        patch.setattr(nn.init, "xavier_uniform_", record)
        model = _build(query_mode)
    return model, calls


@pytest.mark.parametrize("name", XAVIER_MATRICES)
def test_matrices_are_xavier_uniform(name: str) -> None:
    """Each matrix is uniform in +-sqrt(6 / (fan_in + fan_out)), wider than the default +-1 / sqrt(fan_in)."""
    weight = _build("selection").get_parameter(name).detach()
    fan_out, fan_in = weight.shape
    bound = math.sqrt(6 / (fan_in + fan_out))
    values = weight.flatten()
    n = values.numel()

    assert values.abs().max() <= bound
    assert values.abs().max() > 1 / math.sqrt(fan_in)  # the default kaiming-uniform bound: 1.7 to 2 times smaller
    assert values.std().item() == pytest.approx(bound / math.sqrt(3), rel=0.01)
    assert abs(values.mean().item()) < 5 * bound / math.sqrt(3 * n)
    counts = torch.histc(values, bins=10, min=-bound, max=bound)
    assert counts.sum() == n
    assert ((counts - n / 10).abs() < 0.05 * n / 10).all()  # flat: every tenth of the range holds a tenth


def test_only_matrices_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """Xavier initializes the three matrices only, and the rest of the model is exactly the one without it."""
    model = _build("selection")
    reference, calls = _without_xavier("selection", monkeypatch)
    state, reference_state = model.state_dict(), reference.state_dict()

    expected = [id(reference.get_parameter(name)) for name in XAVIER_MATRICES]
    assert sorted(id(tensor) for tensor in calls) == sorted(expected)
    assert state.keys() == reference_state.keys()
    for name, tensor in state.items():
        assert torch.equal(tensor, reference_state[name]) == (name not in XAVIER_MATRICES), name


def test_biases_keep_default() -> None:
    """The biases of the two modules keep the default initialization of ``nn.Linear``: uniform in +-1 / sqrt(fan_in)."""
    model = _build("selection")
    for module in (model.selection.enc_output, *model.ref_point_head.layers):
        assert module.bias.abs().max() <= 1 / math.sqrt(module.in_features)
        assert module.bias.abs().max() > 0


def test_learned_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """With learned queries there is no enc_output nor ref_point_head: xavier is never applied."""
    model = _build("learned")
    reference, calls = _without_xavier("learned", monkeypatch)

    assert calls == []
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, reference.state_dict()[name]), name
