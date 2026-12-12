# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the YAML files of the ten runs of phase 2 (EODT_SPEC.md §9.2): each changes one thing of its reference.

- runs 1, 2, 4 and 5: 18 epochs instead of 12, for the baseline with the decoder of the 2XL and EoDT ``selection``, on
  ViT-B and ViT-L;
- runs 3 and 6: L2 = 4 instead of 3 on EoDT-B and L2 = 6 instead of 4 on EoDT-L, with 12 epochs;
- runs 7, 8 and 9: another input of EoDT-B, 504 px at patch 14, 720 and 880 px at patch 20: resolution and patch are
  one factor, and ``positional_encoding_size`` follows from them without being written;
- run 10: the reference of EoDT-B again with seed 1, to estimate the noise.

The file of a run must be its reference with that change, its own output directory and its own W&B run, and nothing
else: the whole files are compared, then the configurations that they build, with all their defaults.
"""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from rfdetr.models.eodt import load_configs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RUNS = "/leonardo_work/IscrC_EoDT/tcentonz/runs"
EODT_B = "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit.yaml"
EPOCHS_18 = [("train_config", "epochs", 12, 18)]
# the ten runs, in the order of §9.2: the reference, then section, key, old and new value of every key of the change
RUNS_OF_PHASE_2 = {
    "baseline/baseline_vitb_576_2xldec_lrcd1_ep18.yaml": ("baseline/baseline_vitb_576_2xldec_lrcd1.yaml", EPOCHS_18),
    "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit_ep18.yaml": (
        EODT_B,
        EPOCHS_18,
    ),
    "eodt/eodt_vitb_576_l2-4_selection_lrcd1_audit.yaml": (EODT_B, [("model_config", "num_l2_blocks", 3, 4)]),
    "baseline/baseline_vitl_576_2xldec_lrcd1_ep18.yaml": ("baseline/baseline_vitl_576_2xldec_lrcd1.yaml", EPOCHS_18),
    "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit_ep18.yaml": (
        "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml",
        EPOCHS_18,
    ),
    "eodt/eodt_vitl_576_l2-6_selection_lrcd1_audit.yaml": (
        "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml",
        [("model_config", "num_l2_blocks", 4, 6)],
    ),
    "eodt/eodt_vitb_504p14_l2-3_selection_lrcd1_audit.yaml": (
        EODT_B,
        [("model_config", "resolution", 576, 504), ("model_config", "patch_size", 16, 14)],
    ),
    "eodt/eodt_vitb_720p20_l2-3_selection_lrcd1_audit.yaml": (
        EODT_B,
        [("model_config", "resolution", 576, 720), ("model_config", "patch_size", 16, 20)],
    ),
    "eodt/eodt_vitb_880p20_l2-3_selection_lrcd1_audit.yaml": (
        EODT_B,
        [("model_config", "resolution", 576, 880), ("model_config", "patch_size", 16, 20)],
    ),
    "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit_seed1.yaml": (EODT_B, [("train_config", "seed", 0, 1)]),
}
# fields that the configuration derives from the change: the grid of 880 px at patch 20 is 44 x 44, the others 36 x 36
DERIVED = {
    "eodt/eodt_vitb_880p20_l2-3_selection_lrcd1_audit.yaml": {("model_config", "positional_encoding_size"): (36, 44)},
}
EACH_RUN = pytest.mark.parametrize("name", list(RUNS_OF_PHASE_2), ids=[Path(name).stem for name in RUNS_OF_PHASE_2])


def _read(name: str) -> dict[str, Any]:
    """Read a YAML file of ``configs`` (``eodt/...`` or ``baseline/...``) as plain data."""
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


@EACH_RUN
def test_file_is_the_reference_with_one_change(name: str) -> None:
    """The whole file equals the reference with the change and the names of the run: any other difference fails."""
    reference, changes = RUNS_OF_PHASE_2[name]
    expected = copy.deepcopy(_read(reference))
    for section, key, old, new in changes:
        assert expected["model"][section]["init_args"][key] == old
        expected["model"][section]["init_args"][key] = new
    stem = Path(name).stem
    expected["model"]["train_config"]["init_args"].update(output_dir=f"{RUNS}/{stem}", run=stem)

    assert _read(name) == expected


@EACH_RUN
def test_configurations_differ_only_in_the_change(name: str) -> None:
    """Built with every default, the configurations differ in the change, in what derives from it and in the names."""
    reference, expected = RUNS_OF_PHASE_2[name]
    built, base = load_configs(CONFIGS / name), load_configs(CONFIGS / reference)
    changes = {}
    for label, config, base_config in zip(("model_config", "train_config"), built, base):
        assert type(config) is type(base_config)
        values, base_values = config.model_dump(), base_config.model_dump()
        assert set(values) == set(base_values)
        changes |= {(label, k): (base_values[k], v) for k, v in values.items() if base_values[k] != v}

    for key in ("output_dir", "run"):
        assert changes.pop(("train_config", key))[1].endswith(Path(name).stem)
    assert changes == {(section, key): (old, new) for section, key, old, new in expected} | DERIVED.get(name, {})


def test_output_dirs_are_new() -> None:
    """No other YAML file of configs writes to the output directory of a run of phase 2."""
    output_dirs = {
        f"{folder}/{path.name}": _read(f"{folder}/{path.name}")["model"]["train_config"]["init_args"]["output_dir"]
        for folder in ("eodt", "baseline")
        for path in (CONFIGS / folder).glob("*.yaml")
    }
    used = [output_dir for name, output_dir in output_dirs.items() if name not in RUNS_OF_PHASE_2]

    assert len({output_dirs[name] for name in RUNS_OF_PHASE_2}) == len(RUNS_OF_PHASE_2) == 10
    for name in RUNS_OF_PHASE_2:
        assert output_dirs[name] not in used, name
