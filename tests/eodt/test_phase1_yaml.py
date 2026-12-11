# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the YAML files of the nine runs of phase 1, after the audit of 07/12/2026, and for GroupDetrBaselineConfig.

Every run has 12 epochs, 576 px, patch 16, the recipe lrcd1, and an output directory and W&B run (the name of its file)
that no other YAML file uses, so that no old run is overwritten. Key by key:
- runs 1-4, EoDT-S and EoDT-L ``selection`` and ``learned``: the files of the runs with the recipe lrcd1 but
  output directory and W&B run (suffix ``_audit``: the code after the audit);
- runs 6-7, EoDT-B ``selection`` and ``learned``: the model of the benchmark's EoDT-B, the training of EoDT-S lrcd1 but
  output directory and W&B run;
- run 5, baseline ViT-B with the decoder of the 2XL: the model of the benchmark's ``baseline_vitb_576_2xldec.yaml``,
  which is the 2XL's backbone setting on ViT-B (blocks 3, 6 and 9 of 12 with global attention), and the training of
  ``baseline_medium_win_lrcd1.yaml`` but output directory and W&B run;
- run 8, baseline Medium with registers and 13 groups: ``baseline_medium_win_lrcd1.yaml`` but ``group_detr``, in
  :class:`GroupDetrBaselineConfig`; run 9, Medium without registers and one group: ``rfdetr_medium_gd13.yaml`` but
  ``group_detr``. Their two reference files differ only in the registers and the groups (and the class), and the
  built models differ only in the tensors that Group DETR copies.
"""

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pydantic import ValidationError

from rfdetr.models.backbone.dinov2 import compute_window_block_indexes
from rfdetr.models.eodt import BaselineConfig, EoDTConfig, GroupDetrBaselineConfig, PublishedMediumConfig, load_configs
from rfdetr.models.eodt.train import wandb_tags
from rfdetr.models.lwdetr import build_model_from_config
from rfdetr.training.module_model import RFDETRModelModule
from tests.eodt.conftest import _local_copies

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RUNS = "/leonardo_work/IscrC_EoDT/tcentonz/runs"
EODT_RECIPE = "eodt/eodt_vits_576_l2-3_selection_lrcd1.yaml"
MEDIUM = "baseline/baseline_medium_win_lrcd1.yaml"
MEDIUM_GD13 = "baseline/rfdetr_medium_gd13.yaml"
RUN_8 = "baseline/baseline_medium_win_gd13_lrcd1.yaml"
RUN_9 = "baseline/rfdetr_medium_gd1.yaml"
GROUPS = 13
# the nine runs, in the order of the request; for each, the file it copies and the file of its training (None: the same)
RUNS_OF_PHASE_1 = {
    "eodt/eodt_vits_576_l2-3_selection_lrcd1_audit.yaml": ("eodt/eodt_vits_576_l2-3_selection_lrcd1.yaml", None),
    "eodt/eodt_vits_576_l2-3_learned_lrcd1_audit.yaml": ("eodt/eodt_vits_576_l2-3_learned_lrcd1.yaml", None),
    "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml": ("eodt/eodt_vitl_576_l2-4_selection_lrcd1.yaml", None),
    "eodt/eodt_vitl_576_l2-4_learned_lrcd1_audit.yaml": ("eodt/eodt_vitl_576_l2-4_learned_lrcd1.yaml", None),
    "baseline/baseline_vitb_576_2xldec_lrcd1.yaml": ("baseline/baseline_vitb_576_2xldec.yaml", MEDIUM),
    "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit.yaml": ("eodt/eodt_vitb_576_l2-3_selection.yaml", EODT_RECIPE),
    "eodt/eodt_vitb_576_l2-3_learned_lrcd1_audit.yaml": ("eodt/eodt_vitb_576_l2-3_learned.yaml", EODT_RECIPE),
    RUN_8: (MEDIUM, None),
    RUN_9: (MEDIUM_GD13, None),
}
# the model keys that each run changes with respect to the file it copies
MODEL_CHANGES = {RUN_8: {"group_detr": GROUPS}, RUN_9: {"group_detr": 1}}
# Group DETR copies the queries (13 x 300 rows) and the first stage of the two-stage selection (one per group)
GROUP_COPIES = ("transformer.enc_output.", "transformer.enc_output_norm.", "transformer.enc_out_class_embed.")
GROUP_COPIES += ("transformer.enc_out_bbox_embed.",)
GROUP_ROWS = ("query_feat.weight", "refpoint_embed.weight")


def _read(name: str) -> dict[str, Any]:
    """Read the ``model`` section of a YAML file of ``configs`` (``eodt/...`` or ``baseline/...``) as plain data."""
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))["model"]


def _changed(base: dict[str, Any], derived: dict[str, Any]) -> dict[str, Any]:
    """The keys of ``derived`` whose value differs from ``base``; both hold the same keys."""
    assert set(derived) == set(base)
    return {key: value for key, value in derived.items() if base[key] != value}


def _own_run(name: str) -> dict[str, str]:
    """The training keys that only name the run of a file: its output_dir and W&B run, both the name of the file."""
    stem = Path(name).stem
    return {"output_dir": f"{RUNS}/{stem}", "run": stem}


@pytest.mark.parametrize("name", list(RUNS_OF_PHASE_1), ids=[Path(name).stem for name in RUNS_OF_PHASE_1])
def test_copy_of_reference_but_names(name: str) -> None:
    """The model is the reference's (but the groups of runs 8 and 9); the training is the recipe's but the names."""
    reference, recipe = RUNS_OF_PHASE_1[name]
    content, base = _read(name), _read(reference)
    training = _read(recipe)["train_config"] if recipe else base["train_config"]

    model, base_model = content["model_config"], base["model_config"]
    if name == RUN_8:  # the only class that takes the baseline with registers and Group DETR
        assert base_model["class_path"] == "rfdetr.models.eodt.BaselineConfig"
        assert model["class_path"] == "rfdetr.models.eodt.GroupDetrBaselineConfig"
    else:
        assert model["class_path"] == base_model["class_path"]
    assert _changed(base_model["init_args"], model["init_args"]) == MODEL_CHANGES.get(name, {})
    assert content["train_config"]["class_path"] == training["class_path"]
    assert _changed(training["init_args"], content["train_config"]["init_args"]) == _own_run(name)


@pytest.mark.parametrize("name", list(RUNS_OF_PHASE_1), ids=[Path(name).stem for name in RUNS_OF_PHASE_1])
def test_setting_of_phase_1(name: str) -> None:
    """12 epochs, 576 px, patch 16, recipe lrcd1, bf16 on 4 GPU; the W&B run is the name of the file."""
    model_config, train_config = load_configs(CONFIGS / name)

    assert (model_config.resolution, model_config.patch_size) == (576, 16)
    assert train_config.epochs == 12 and train_config.lr_component_decay == 1.0
    assert (train_config.amp_dtype, train_config.devices, train_config.batch_size) == ("bf16", 4, 4)
    assert train_config.wandb and train_config.run == Path(name).stem


def test_output_dirs_are_new() -> None:
    """No other YAML file of configs writes to the output directory of a run of phase 1."""
    others = {
        path.relative_to(CONFIGS).as_posix(): _read(path.relative_to(CONFIGS).as_posix())["train_config"]["init_args"]
        for folder in ("eodt", "baseline")
        for path in (CONFIGS / folder).glob("*.yaml")
    }
    used = {name: args["output_dir"] for name, args in others.items() if name not in RUNS_OF_PHASE_1}

    for name in RUNS_OF_PHASE_1:
        assert others[name]["output_dir"] not in used.values(), name


@pytest.mark.parametrize(
    ("name", "backbone", "l2", "mode"),
    [
        ("eodt/eodt_vits_576_l2-3_selection_lrcd1_audit.yaml", "vit_small_patch14_reg4_dinov2", 3, "selection"),
        ("eodt/eodt_vits_576_l2-3_learned_lrcd1_audit.yaml", "vit_small_patch14_reg4_dinov2", 3, "learned"),
        ("eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml", "vit_large_patch14_reg4_dinov2", 4, "selection"),
        ("eodt/eodt_vitl_576_l2-4_learned_lrcd1_audit.yaml", "vit_large_patch14_reg4_dinov2", 4, "learned"),
        ("eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit.yaml", "vit_base_patch14_reg4_dinov2", 3, "selection"),
        ("eodt/eodt_vitb_576_l2-3_learned_lrcd1_audit.yaml", "vit_base_patch14_reg4_dinov2", 3, "learned"),
    ],
    ids=["s_selection", "s_learned", "l_selection", "l_learned", "b_selection", "b_learned"],
)
def test_eodt_runs(name: str, backbone: str, l2: int, mode: str) -> None:
    """Runs 1-4 and 6-7: the size, L2 and query mode of the request, 300 queries, no Group DETR."""
    config = load_configs(CONFIGS / name)[0]

    assert type(config) is EoDTConfig
    assert (config.backbone_name, config.num_l2_blocks, config.query_mode) == (backbone, l2, mode)
    assert (config.num_queries, config.group_detr) == (300, 1)


def test_vitb_baseline_has_the_2xl_backbone_setting() -> None:
    """Run 5: DINOv2-B with registers, the 2XL's out_feature_indexes and 2 windows; global attention in 3, 6 and 9."""
    config = load_configs(CONFIGS / "baseline/baseline_vitb_576_2xldec_lrcd1.yaml")[0]
    table7 = _read("baseline/rfdetr_table7_2xl.yaml")["model_config"]["init_args"]

    assert type(config) is BaselineConfig and config.registers and config.dinov2_size == "base"
    for key in ("out_feature_indexes", "num_windows", "hidden_dim", "dec_layers", "sa_nheads", "ca_nheads"):
        assert getattr(config, key) == table7[key], key
    assert config.dec_n_points == table7["dec_n_points"] and config.projector_scale == table7["projector_scale"]
    windowed = compute_window_block_indexes(config.out_feature_indexes)
    assert sorted(set(range(12)) - set(windowed)) == [3, 6, 9]  # 3 of 12, as the Medium and the 2XL


def test_references_of_runs_8_and_9_differ_in_registers_and_groups_only() -> None:
    """baseline_medium_win_lrcd1.yaml and rfdetr_medium_gd13.yaml: same values but encoder, groups and class."""
    medium, gd13 = _read(MEDIUM), _read(MEDIUM_GD13)

    assert _changed(medium["model_config"]["init_args"], gd13["model_config"]["init_args"]) == {
        "encoder": "dinov2_windowed_small",
        "group_detr": GROUPS,
    }
    assert medium["model_config"]["init_args"]["encoder"] == "dinov2_registers_windowed_small"
    assert _changed(medium["train_config"]["init_args"], gd13["train_config"]["init_args"]) == _own_run(MEDIUM_GD13)


def test_runs_8_and_9_classes_and_tags() -> None:
    """Run 8 has registers and 13 groups, run 9 neither; W&B marks only run 8 as Group DETR."""
    run_8, run_9 = load_configs(CONFIGS / RUN_8)[0], load_configs(CONFIGS / RUN_9)[0]

    assert type(run_8) is GroupDetrBaselineConfig and run_8.registers and run_8.group_detr == GROUPS
    assert type(run_9) is PublishedMediumConfig and not run_9.registers and run_9.group_detr == 1
    assert wandb_tags(run_8, "run") == ["run", "baseline", "groupdetr"]
    assert wandb_tags(run_9, "run") == ["run", "baseline"]


def test_group_detr_baseline_config() -> None:
    """GroupDetrBaselineConfig takes the encoders of BaselineConfig and any written number of groups.

    BaselineConfig still takes one group only, so the rings of the baseline stay without Group DETR.
    """
    arguments = {**_read(RUN_8)["model_config"]["init_args"], "device": "cpu"}
    GroupDetrBaselineConfig(**arguments)
    GroupDetrBaselineConfig(**{**arguments, "encoder": "dinov2_registers_windowed_base", "out_feature_indexes": [12]})

    with pytest.raises(ValidationError, match="group_detr"):
        BaselineConfig(**arguments)
    with pytest.raises(ValidationError, match="group_detr"):
        GroupDetrBaselineConfig(**{key: value for key, value in arguments.items() if key != "group_detr"})
    with pytest.raises(ValidationError, match="encoder"):
        GroupDetrBaselineConfig(**{**arguments, "encoder": "dinov2_windowed_small"})


def _shapes(name: str) -> dict[str, torch.Size]:
    """Shapes of the parameters and buffers of the model built from a YAML file, on CPU."""
    config = load_configs(CONFIGS / name)[0].model_copy(update={"device": "cpu"})
    torch.manual_seed(0)
    return {key: tensor.shape for key, tensor in build_model_from_config(config).state_dict().items()}


def _differ_only_in_groups(one_group: dict[str, torch.Size], groups: dict[str, torch.Size]) -> None:
    """The model with 13 groups is the one with one group plus the copies of Group DETR."""
    extra = set(groups) - set(one_group)
    assert not set(one_group) - set(groups)
    assert extra and all(key.startswith(GROUP_COPIES) and key.split(".")[2] != "0" for key in extra), extra
    for key, shape in one_group.items():
        expected = (GROUPS * shape[0], *shape[1:]) if key in GROUP_ROWS else shape
        assert groups[key] == expected, key


@pytest.mark.parametrize(
    ("one_group", "groups", "registers"),
    [(MEDIUM, RUN_8, True), (RUN_9, MEDIUM_GD13, False)],
    ids=["run_8", "run_9"],
)
def test_built_models_differ_only_in_groups(one_group: str, groups: str, registers: bool) -> None:
    """Built by RF-DETR, runs 8 and 9 differ from their references only in what Group DETR copies."""
    first, second = _shapes(one_group), _shapes(groups)

    _differ_only_in_groups(first, second)
    has_registers = "backbone.0.encoder.encoder.embeddings.register_tokens" in first
    assert has_registers == registers


@pytest.fixture
def local_run_8(tmp_path: Path) -> Callable[..., Path]:
    """Return a writer of copies of run 8's YAML that run on this PC (coco_mini, CPU, no W&B)."""
    return _local_copies(CONFIGS / RUN_8, tmp_path, itertools.count())


def test_run_8_trains_with_13_groups(local_run_8: Callable[..., Path], coco_mini_batch: Callable) -> None:
    """Run 8 builds in the training path with 13 x 300 queries in training and 300 in evaluation."""
    model_config, train_config = load_configs(local_run_8(train_changes={"batch_size": 2}))
    model_config.device = "cpu"
    torch.manual_seed(0)
    module = RFDETRModelModule(model_config, train_config)
    samples, targets = coco_mini_batch(module.model_config, module.train_config)

    outputs = module.model.train()(samples, targets)
    assert outputs["pred_logits"].shape[1] == GROUPS * 300
    assert module.criterion.group_detr == GROUPS
    with torch.no_grad():
        assert module.model.eval()(samples)["pred_logits"].shape[1] == 300
