# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the YAML files of the scaling to ViT-L and ViT-B and of the ablation ``learned`` with the recipe lrcd1.

Decided on 14/11/2026 (EODT_SPEC.md §0, "Scaling"). These tests check, key by key, that:
- EoDT-L and EoDT-S ``learned`` have the model of their reference file (the benchmark's EoDT-L, the ``learned`` run of
  step 6) and the training of ``eodt_vits_576_l2-3_selection_lrcd1.yaml`` but output directory and W&B run;
- EoDT-L ``learned`` (ablation of EoDT-L, recipe lrcd1) is EoDT-L ``selection`` but ``query_mode``, output directory and
  W&B run;
- the baselines on ViT-L (decoders of the Max and of the 2XL) and on ViT-B have the model of
  ``baseline_medium_win_lrcd1.yaml`` with the encoder and ``out_feature_indexes`` of the decision and the windows and
  decoder of the Table 7 file, and the training of ``baseline_medium_win_lrcd1.yaml`` (``baseline_medium_win.yaml``
  for ViT-B, latency only) but output directory and W&B run;
- with ``out_feature_indexes`` [6, 12, 18, 24] RF-DETR gives global attention to blocks 6, 12 and 18 (from 0) only.

The test jobs are checked by ``test_leonardo_files.py``, and so is the W&B run name of every YAML.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

from rfdetr.models.backbone.dinov2 import compute_window_block_indexes
from rfdetr.models.eodt import BaselineConfig, EoDTConfig, load_configs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RUNS = "/leonardo_work/IscrC_EoDT/tcentonz/runs"
EODT_RECIPE = "eodt/eodt_vits_576_l2-3_selection_lrcd1.yaml"
MEDIUM = "baseline/baseline_medium_win_lrcd1.yaml"
# the keys that the baselines take from the Table 7 file: windows and decoder
TABLE7_KEYS = ("num_windows", "hidden_dim", "dec_layers", "sa_nheads", "ca_nheads", "dec_n_points")
VITL = "dinov2_registers_windowed_large"
VITL_INDEXES = [6, 12, 18, 24]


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


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("eodt/eodt_vitl_576_l2-4_selection_lrcd1.yaml", "eodt/eodt_vitl_576_l2-4_selection.yaml"),
        ("eodt/eodt_vits_576_l2-3_learned_lrcd1.yaml", "eodt/eodt_vits_576_l2-3_learned.yaml"),
    ],
    ids=["eodt_vitl", "eodt_vits_learned"],
)
def test_eodt_model_of_reference_and_recipe_lrcd1(name: str, reference: str) -> None:
    """The model is the one of the reference file; the training is EoDT-S's lrcd1 but output_dir and run."""
    content, recipe = _read(name), _read(EODT_RECIPE)

    assert content["model_config"] == _read(reference)["model_config"]  # class path and every key
    assert content["train_config"]["class_path"] == recipe["train_config"]["class_path"]
    assert _changed(recipe["train_config"]["init_args"], content["train_config"]["init_args"]) == _own_run(name)

    model_config, train_config = load_configs(CONFIGS / name)
    assert type(model_config) is EoDTConfig
    assert train_config.lr_component_decay == 1.0


def test_vitl_learned_differs_from_selection_only_in_query_mode_and_names() -> None:
    """EoDT-L learned is the file of EoDT-L selection with query_mode learned, its own output_dir and W&B run."""
    name = "eodt/eodt_vitl_576_l2-4_learned_lrcd1.yaml"
    content, selection = _read(name), _read("eodt/eodt_vitl_576_l2-4_selection_lrcd1.yaml")

    for section in ("model_config", "train_config"):
        assert content[section]["class_path"] == selection[section]["class_path"]
    model_changes = _changed(selection["model_config"]["init_args"], content["model_config"]["init_args"])
    assert model_changes == {"query_mode": "learned"}
    assert _changed(selection["train_config"]["init_args"], content["train_config"]["init_args"]) == _own_run(name)

    model_config, train_config = load_configs(CONFIGS / name)
    assert type(model_config) is EoDTConfig and model_config.query_mode == "learned"
    assert train_config.lr_component_decay == 1.0


@pytest.mark.parametrize(
    ("name", "table7", "encoder", "out_feature_indexes", "recipe"),
    [
        ("baseline/baseline_vitl_576_maxdec_lrcd1.yaml", "max", VITL, VITL_INDEXES, MEDIUM),
        ("baseline/baseline_vitl_576_2xldec_lrcd1.yaml", "2xl", VITL, VITL_INDEXES, MEDIUM),
        (
            "baseline/baseline_vitb_576_2xldec.yaml",
            "2xl",
            "dinov2_registers_windowed_base",
            [3, 6, 9, 12],
            "baseline/baseline_medium_win.yaml",  # latency only: the training of the other untrained models
        ),
    ],
    ids=["vitl_maxdec", "vitl_2xldec", "vitb_2xldec"],
)
def test_baseline_model_and_recipe(
    name: str, table7: str, encoder: str, out_feature_indexes: list[int], recipe: str
) -> None:
    """The Medium of the baseline with the encoder of the decision and the windows and decoder of Table 7.

    Resolution, patch, positional embedding, projector, queries, one group and classes stay those of the Medium.
    """
    content, medium = _read(name), _read(MEDIUM)["model_config"]
    table7_args = _read(f"baseline/rfdetr_table7_{table7}.yaml")["model_config"]["init_args"]
    recipe_train = _read(recipe)["train_config"]

    assert content["model_config"]["class_path"] == medium["class_path"]
    assert content["model_config"]["init_args"] == {
        **medium["init_args"],
        "encoder": encoder,
        "out_feature_indexes": out_feature_indexes,
        **{key: table7_args[key] for key in TABLE7_KEYS},
    }
    assert content["train_config"]["class_path"] == recipe_train["class_path"]
    assert _changed(recipe_train["init_args"], content["train_config"]["init_args"]) == _own_run(name)

    model_config, _ = load_configs(CONFIGS / name)
    assert type(model_config) is BaselineConfig and model_config.registers


def test_global_attention_blocks_of_vitl() -> None:
    """With [6, 12, 18, 24] RF-DETR puts in windows every block but 6, 12 and 18, counted from 0.

    ``compute_window_block_indexes`` takes the exported stages (from 1) as block indexes (from 0): the global blocks
    are the 7th, 13th and 19th, each right after an exported block, and the last block is windowed. This matters with
    2 windows (decoder of the 2XL); with 1 window (decoder of the Max) the window is the whole image, so every block
    attends globally.
    """
    for name, windows in (
        ("baseline/baseline_vitl_576_maxdec_lrcd1.yaml", 1),
        ("baseline/baseline_vitl_576_2xldec_lrcd1.yaml", 2),
    ):
        model_config, _ = load_configs(CONFIGS / name)
        windowed = compute_window_block_indexes(model_config.out_feature_indexes)

        assert model_config.num_windows == windows
        assert sorted(set(range(24)) - set(windowed)) == [6, 12, 18]
