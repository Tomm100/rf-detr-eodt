# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for RF-DETR Medium as published, trained with our recipe and Group DETR (``rfdetr_medium_gd13.yaml``).

Covers:
- the YAML file: the model is ``RFDETRMediumConfig`` field by field, without RF-DETR's checkpoint and with 13 groups;
  the training is the one of ``baseline_medium_win_lrcd1.yaml`` but output directory and W&B run;
- ``PublishedMediumConfig`` takes only DINOv2-S without registers, and the number of groups must be written;
- the encoder starts from ``facebook/dinov2-small`` resampled to patch 16 and to the 36 x 36 grid, exactly as timm
  resamples its DINOv2-S without registers;
- RF-DETR's Group DETR as it is: 13 copies of the first stage and 13 x 300 queries in training; forward and backward
  with RF-DETR's criterion on 2 coco_mini images give a gradient to every group; a group does not see the others;
- evaluation and inference use the first group only: 300 queries and 300 detections per image;
- the trained checkpoint, with its 13 groups, loads strictly in the path of ``evaluate_published.py`` and of the
  latency benchmark.

ViT-S at 576 px on CPU.
"""

import itertools
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import timm
import torch
import yaml
from huggingface_hub import hf_hub_download
from pydantic import ValidationError
from safetensors.torch import load_file
from torch import nn

from rfdetr.config import RFDETRMediumConfig
from rfdetr.models.eodt import PublishedMediumConfig, load_configs
from rfdetr.models.eodt.benchmark import build_inference_model, build_model_with_weights
from rfdetr.models.lwdetr import build_model_from_config
from rfdetr.training.module_model import RFDETRModelModule
from tests.eodt.conftest import _local_copies
from tests.eodt.vit_names import eodt_vit_name

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "baseline"
YAML = CONFIGS / "rfdetr_medium_gd13.yaml"
RECIPE = CONFIGS / "baseline_medium_win_lrcd1.yaml"
RUNS = "/leonardo_work/IscrC_EoDT/tcentonz/runs"
GROUPS, QUERIES, LOGITS = 13, 300, 91
GRID = 36  # 576 px / patch 16
PATCH_EMBED = "embeddings.patch_embeddings.projection.weight"
POS_EMBED = "embeddings.position_embeddings"
MASK_TOKEN = "embeddings.mask_token"
TIMM_VITS_NO_REGISTERS = "vit_small_patch14_dinov2.lvd142m"
FIRST_STAGE = ("enc_output", "enc_output_norm", "enc_out_class_embed", "enc_out_bbox_embed")
# without a gradient at the first step, as in test_baseline_build.py: mask_token is unused, and the first two layers
# of the box MLPs get zero because RF-DETR initializes their last layer to zero; here for every group's first stage
NO_GRADIENT = {"backbone.0.encoder.encoder.embeddings.mask_token"}
ZERO_GRADIENT = {
    f"{mlp}.layers.{layer}.{kind}"
    for mlp in ("bbox_embed", *(f"transformer.enc_out_bbox_embed.{group}" for group in range(GROUPS)))
    for layer in (0, 1)
    for kind in ("weight", "bias")
}


def _read(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def local_yaml(tmp_path: Path) -> Callable[..., Path]:
    """Return a writer of copies of the run's YAML that run on this PC (coco_mini, CPU, no W&B)."""
    return _local_copies(YAML, tmp_path, itertools.count())


def _module(path: Path) -> RFDETRModelModule:
    """Build the Lightning module from a YAML file on CPU, with a fixed seed."""
    model_config, train_config = load_configs(path)
    model_config.device = "cpu"
    torch.manual_seed(0)
    return RFDETRModelModule(model_config, train_config)


def test_model_is_rfdetr_medium() -> None:
    """Every field of RFDETRMediumConfig, without RF-DETR's checkpoint, has its value; 13 groups, no registers."""
    config = load_configs(YAML)[0]
    medium = RFDETRMediumConfig(pretrain_weights=None).model_dump()

    assert type(config) is PublishedMediumConfig
    assert {name: config.model_dump()[name] for name in medium} == medium
    assert set(config.model_dump()) - set(medium) == {"projector"} and config.projector
    assert config.group_detr == GROUPS == medium["group_detr"]
    assert config.pretrain_weights is None and not config.registers


def test_training_of_the_baseline() -> None:
    """The training is the one of baseline_medium_win_lrcd1.yaml: only the output directory and the W&B run differ."""
    recipe, train = _read(RECIPE)["model"]["train_config"], _read(YAML)["model"]["train_config"]

    assert train["class_path"] == recipe["class_path"]
    assert set(train["init_args"]) == set(recipe["init_args"])
    changes = {key: value for key, value in train["init_args"].items() if recipe["init_args"][key] != value}
    assert changes == {"output_dir": f"{RUNS}/{YAML.stem}", "run": YAML.stem}


def test_config_takes_dinov2_small_and_written_groups() -> None:
    """DINOv2-S without registers only, and the number of groups must be in the YAML file."""
    arguments = {**_read(YAML)["model"]["model_config"]["init_args"], "device": "cpu"}
    PublishedMediumConfig(**arguments)

    with pytest.raises(ValidationError, match="encoder"):
        PublishedMediumConfig(**{**arguments, "encoder": "dinov2_registers_windowed_small"})
    with pytest.raises(ValidationError, match="group_detr"):
        PublishedMediumConfig(**{key: value for key, value in arguments.items() if key != "group_detr"})


@pytest.fixture(scope="module")
def encoder() -> nn.Module:
    """DINOv2 encoder of the model built from the run's YAML."""
    torch.manual_seed(0)
    config = load_configs(YAML)[0].model_copy(update={"device": "cpu"})
    return build_model_from_config(config).backbone[0].encoder.encoder.eval()


def test_encoder_loads_dinov2_small(encoder: nn.Module) -> None:
    """The encoder has exactly the keys of ``facebook/dinov2-small``; every tensor but the two resampled equals it."""
    checkpoint = load_file(hf_hub_download("facebook/dinov2-small", "model.safetensors"))
    loaded = encoder.state_dict()

    assert encoder.config.num_register_tokens == 0
    assert set(loaded) == set(checkpoint)
    for key in set(loaded) - {PATCH_EMBED, POS_EMBED}:
        assert torch.equal(loaded[key], checkpoint[key]), key
    assert loaded[PATCH_EMBED].shape == (384, 3, 16, 16)
    assert loaded[POS_EMBED].shape == (1, 1 + GRID * GRID, 384)
    assert torch.equal(loaded[POS_EMBED][:, :1], checkpoint[POS_EMBED][:, :1])  # the position of CLS is kept


def test_encoder_same_weights_as_timm(encoder: nn.Module) -> None:
    """Every DINOv2 tensor equals the one timm loads for its DINOv2-S without registers at patch 16 and 576 px."""
    vit = timm.create_model(TIMM_VITS_NO_REGISTERS, pretrained=True, patch_size=16, img_size=576, num_classes=0)
    expected_state = vit.state_dict()

    compared = set()
    for key, tensor in encoder.state_dict().items():
        if key == MASK_TOKEN:
            continue
        timm_name = eodt_vit_name(key)
        expected = expected_state[timm_name]
        if match := re.search(r"\.(query|key|value)\.", key):
            third = expected.shape[0] // 3
            index = ("query", "key", "value").index(match.group(1))
            expected = expected[index * third : (index + 1) * third]
        assert torch.equal(tensor, expected), f"{key} -> {timm_name}"
        compared.add(timm_name)

    assert compared == set(expected_state)
    assert vit.patch_embed.grid_size == (GRID, GRID)


def test_group_detr_structure(local_yaml: Callable[..., Path]) -> None:
    """13 copies of the first stage, 13 x 300 queries, the decoder splits them into 13 groups."""
    module = _module(local_yaml())
    model = module.model

    assert model.group_detr == GROUPS and model.num_queries == QUERIES
    assert model.query_feat.num_embeddings == model.refpoint_embed.num_embeddings == GROUPS * QUERIES
    for name in FIRST_STAGE:
        assert len(getattr(model.transformer, name)) == GROUPS, name
    assert all(layer.group_detr == GROUPS for layer in model.transformer.decoder.layers)
    assert module.criterion.group_detr == GROUPS


def _loss(module: RFDETRModelModule, outputs: dict[str, Any], targets: list[dict[str, Any]]) -> torch.Tensor:
    """Weighted loss of RF-DETR's criterion, as training_step sums it."""
    loss_dict = module.criterion(outputs, targets)
    weight_dict = module.criterion.weight_dict
    return torch.stack([loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict]).sum()


def test_forward_backward_coco_mini(local_yaml: Callable[..., Path], coco_mini_batch: Callable) -> None:
    """In training 13 x 300 queries at every output; the loss gives a gradient to every group.

    The gradient is finite and non-zero on every parameter but those of ``NO_GRADIENT`` and ``ZERO_GRADIENT``,
    the first stage of all 13 groups included, and on the query rows of every group.
    """
    module = _module(local_yaml(train_changes={"batch_size": 2}))
    samples, targets = coco_mini_batch(module.model_config, module.train_config)  # data pipeline of the YAML
    model = module.model.train()

    outputs = model(samples, targets)
    loss = _loss(module, outputs, targets)
    loss.backward()

    assert samples.tensors.shape == (2, 3, 576, 576)
    assert outputs["pred_logits"].shape == (2, GROUPS * QUERIES, LOGITS)
    assert outputs["enc_outputs"]["pred_logits"].shape == (2, GROUPS * QUERIES, LOGITS)
    assert [aux["pred_logits"].shape[1] for aux in outputs["aux_outputs"]] == [GROUPS * QUERIES] * 3
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        if name in NO_GRADIENT:
            assert param.grad is None, name
            continue
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert bool(param.grad.abs().sum() > 0) == (name not in ZERO_GRADIENT), name
    for name in ("query_feat", "refpoint_embed"):
        rows = getattr(model, name).weight.grad.view(GROUPS, QUERIES, -1).abs().sum(dim=(1, 2))
        assert (rows > 0).all(), name


def test_groups_do_not_see_each_other(local_yaml: Callable[..., Path], coco_mini_batch: Callable) -> None:
    """In training, changing the queries and the first stage of group 5 leaves every output of group 0 unchanged.

    The decoder has no dropout (RF-DETR's default 0), so two forwards in training mode are deterministic; the
    outputs of group 5 do change, so the change reaches the model.
    """
    module = _module(local_yaml(train_changes={"batch_size": 2}))
    samples, _ = coco_mini_batch(module.model_config, module.train_config)
    model = module.model.train()
    first, changed = slice(0, QUERIES), slice(5 * QUERIES, 6 * QUERIES)

    with torch.no_grad():
        before = model(samples)
        model.query_feat.weight[changed] += 1.0
        model.refpoint_embed.weight[changed] += 0.5
        model.transformer.enc_output[5].weight.mul_(2.0)
        after = model(samples)

    for key in ("pred_logits", "pred_boxes"):
        torch.testing.assert_close(after[key][:, first], before[key][:, first], rtol=0, atol=0)
        torch.testing.assert_close(after["enc_outputs"][key][:, first], before["enc_outputs"][key][:, first])
        assert not torch.allclose(after[key][:, changed], before[key][:, changed]), key


def test_eval_uses_first_group(local_yaml: Callable[..., Path], coco_mini_batch: Callable) -> None:
    """In evaluation 300 queries, from the first group, and 300 detections per image after PostProcess.

    The outputs of the first group do not depend on the other groups: they equal those of the training forward.
    """
    module = _module(local_yaml(train_changes={"batch_size": 2}))
    samples, targets = coco_mini_batch(module.model_config, module.train_config)
    model = module.model

    with torch.no_grad():
        training = model.train()(samples)
        outputs = model.eval()(samples)
        results = module.postprocess(outputs, torch.stack([target["orig_size"] for target in targets]))

    assert outputs["pred_logits"].shape == (2, QUERIES, LOGITS)
    assert outputs["enc_outputs"]["pred_logits"].shape == (2, QUERIES, LOGITS)
    assert all(aux["pred_logits"].shape[1] == QUERIES for aux in outputs["aux_outputs"])
    torch.testing.assert_close(outputs["pred_logits"], training["pred_logits"][:, :QUERIES])
    torch.testing.assert_close(outputs["pred_boxes"], training["pred_boxes"][:, :QUERIES])
    assert [len(result["scores"]) for result in results] == [QUERIES, QUERIES]


def test_checkpoint_loads_for_evaluation_and_benchmark(tmp_path: Path) -> None:
    """A checkpoint with 13 groups loads strictly as evaluate_published.py and the benchmark load it.

    In the inference model (eval, ``export()``) the forward gives the 300 queries of the first group.
    """
    torch.manual_seed(0)
    config = load_configs(YAML)[0].model_copy(update={"device": "cpu"})
    trained = build_model_from_config(config)
    with torch.no_grad():
        trained.query_feat.weight.add_(1.0)  # weights that a fresh build does not have
    checkpoint = tmp_path / "last_ema.pth"
    torch.save({"model": trained.state_dict(), "epoch": 11}, checkpoint)

    model, model_config = build_model_with_weights(model_yaml=YAML, checkpoint=checkpoint)
    assert model_config.group_detr == GROUPS
    for name, tensor in trained.state_dict().items():
        assert torch.equal(model.state_dict()[name], tensor), name

    inference, _ = build_inference_model(model_yaml=YAML, checkpoint=checkpoint)
    with torch.no_grad():
        boxes, logits = inference(torch.randn(1, 3, 576, 576, generator=torch.Generator().manual_seed(0)))[:2]
    assert boxes.shape == (1, QUERIES, 4) and logits.shape == (1, QUERIES, LOGITS)
