# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the YAML files of the six runs of phase 2 (EODT_SPEC.md §9.2): each changes one value of its reference.

- runs 1, 2, 4 and 5: 18 epochs instead of 12, for the baseline with the decoder of the 2XL and EoDT ``selection``, on
  ViT-B and ViT-L;
- runs 3 and 6: L2 = 4 instead of 3 on EoDT-B and L2 = 6 instead of 4 on EoDT-L, with 12 epochs.

The file of a run must be its reference with that value, its own output directory and its own W&B run, and nothing else:
the whole files are compared, then the configurations that they build, with all their defaults.
"""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from rfdetr.models.eodt import load_configs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RUNS = "/leonardo_work/IscrC_EoDT/tcentonz/runs"
EPOCHS_18 = ("train_config", "epochs", 12, 18)
# the six runs, in the order of the request: the reference, then section, key, old and new value of the only change
RUNS_OF_PHASE_2 = {
    "baseline/baseline_vitb_576_2xldec_lrcd1_ep18.yaml": ("baseline/baseline_vitb_576_2xldec_lrcd1.yaml", EPOCHS_18),
    "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit_ep18.yaml": (
        "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit.yaml",
        EPOCHS_18,
    ),
    "eodt/eodt_vitb_576_l2-4_selection_lrcd1_audit.yaml": (
        "eodt/eodt_vitb_576_l2-3_selection_lrcd1_audit.yaml",
        ("model_config", "num_l2_blocks", 3, 4),
    ),
    "baseline/baseline_vitl_576_2xldec_lrcd1_ep18.yaml": ("baseline/baseline_vitl_576_2xldec_lrcd1.yaml", EPOCHS_18),
    "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit_ep18.yaml": (
        "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml",
        EPOCHS_18,
    ),
    "eodt/eodt_vitl_576_l2-6_selection_lrcd1_audit.yaml": (
        "eodt/eodt_vitl_576_l2-4_selection_lrcd1_audit.yaml",
        ("model_config", "num_l2_blocks", 4, 6),
    ),
}
EACH_RUN = pytest.mark.parametrize("name", list(RUNS_OF_PHASE_2), ids=[Path(name).stem for name in RUNS_OF_PHASE_2])


def _read(name: str) -> dict[str, Any]:
    """Read a YAML file of ``configs`` (``eodt/...`` or ``baseline/...``) as plain data."""
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


@EACH_RUN
def test_file_is_the_reference_with_one_change(name: str) -> None:
    """The whole file equals the reference with the new value and the names of the run: any other difference fails."""
    reference, (section, key, old, new) = RUNS_OF_PHASE_2[name]
    expected = copy.deepcopy(_read(reference))
    assert expected["model"][section]["init_args"][key] == old
    expected["model"][section]["init_args"][key] = new
    stem = Path(name).stem
    expected["model"]["train_config"]["init_args"].update(output_dir=f"{RUNS}/{stem}", run=stem)

    assert _read(name) == expected


@EACH_RUN
def test_configurations_differ_in_one_field(name: str) -> None:
    """Built with every default, the configurations differ in that field and in the names: no default depends on it."""
    reference, (section, key, old, new) = RUNS_OF_PHASE_2[name]
    built, base = load_configs(CONFIGS / name), load_configs(CONFIGS / reference)
    changes = {}
    for label, config, base_config in zip(("model_config", "train_config"), built, base):
        assert type(config) is type(base_config)
        values, base_values = config.model_dump(), base_config.model_dump()
        assert set(values) == set(base_values)
        changes |= {(label, k): (base_values[k], v) for k, v in values.items() if base_values[k] != v}

    assert changes.pop((section, key)) == (old, new)
    assert set(changes) == {("train_config", "output_dir"), ("train_config", "run")}


def test_output_dirs_are_new() -> None:
    """No other YAML file of configs writes to the output directory of a run of phase 2."""
    output_dirs = {
        f"{folder}/{path.name}": _read(f"{folder}/{path.name}")["model"]["train_config"]["init_args"]["output_dir"]
        for folder in ("eodt", "baseline")
        for path in (CONFIGS / folder).glob("*.yaml")
    }
    used = [output_dir for name, output_dir in output_dirs.items() if name not in RUNS_OF_PHASE_2]

    assert len({output_dirs[name] for name in RUNS_OF_PHASE_2}) == len(RUNS_OF_PHASE_2) == 6
    for name in RUNS_OF_PHASE_2:
        assert output_dirs[name] not in used, name
