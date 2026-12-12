# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the evaluation without training of RF-DETR's published checkpoints and of our trained ones.

Checked without a GPU and without downloading weights:
- the YAML files of ``configs/eval/`` and the errors of the loader;
- the evaluation keeps the settings of the run YAML and changes only where the data are and how the job runs;
- the published Medium has the architecture of our baseline, apart from the registers;
- the check of the published weights, on a fake checkpoint with 13 groups of queries;
- the labels of the val dataset are the raw COCO ids, which index the class logits;
- ``eval_max_dets`` limits the detections per pair (image, class), not per image (EODT_SPEC.md §6);
- the whole evaluation on coco_mini, with a model that returns the ground truth: every protocol gives 1.
"""

from __future__ import annotations

import importlib.util
from collections import deque
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import Tensor, nn

from rfdetr.config import TrainConfig
from rfdetr.models.eodt import load_configs
from rfdetr.models.eodt import published_eval
from rfdetr.models.eodt.benchmark import published_config
from rfdetr.models.eodt.published_eval import (
    EVAL_CHANGES,
    EvalConfig,
    check_class_ids,
    check_published_weights,
    eval_train_config,
    load_eval_config,
    run_evaluation,
)
from rfdetr.models.lwdetr import build_model_from_config
from rfdetr.models.weights import load_pretrain_weights
from rfdetr.training.coco_map import OnePassCocoMeanAveragePrecision
from rfdetr.training.module_data import RFDETRDataModule
from tests.eodt.test_phase1_yaml import RUNS_OF_PHASE_1
from tests.eodt.test_phase2_yaml import RUNS_OF_PHASE_2

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "configs" / "eval"
LEONARDO_YAML = EVAL_DIR / "rfdetr_medium_val2017.yaml"
LOCAL_YAML = EVAL_DIR / "rfdetr_medium_coco_mini_local.yaml"
RUN_YAML = ROOT / "configs" / "baseline" / "baseline_medium_win_lrcd1.yaml"
COCO_MINI = Path("C:/dev/tesi/data/coco_mini")  # 20 val2017 images (see CLAUDE.md)
# the jobs that evaluate the main runs again, one YAML file of configs/eval/ each
RUN_GROUPS = {
    "runs_vits": [
        "eodt_vits_576_l2-3_selection",
        "eodt_vits_576_l2-3_selection_lrcd1",
        "eodt_vits_576_l2-3_learned_lrcd1",
        "baseline_medium_win",
    ],
    "runs_vitl": [
        "eodt_vitl_576_l2-4_selection_lrcd1",
        "baseline_vitl_576_maxdec_lrcd1",
        "baseline_vitl_576_2xldec_lrcd1",
    ],
    "runs_upperbound": ["rfdetr_table7_2xl_upperbound", "rfdetr_table7_max_upperbound"],
}
# the nine runs of phase 1 (EODT_SPEC.md §9.1), by the runs that are compared
PHASE_1_GROUPS = {
    "runs_phase1_vits": ["eodt_vits_576_l2-3_selection_lrcd1_audit", "eodt_vits_576_l2-3_learned_lrcd1_audit"],
    "runs_phase1_vitl": ["eodt_vitl_576_l2-4_selection_lrcd1_audit", "eodt_vitl_576_l2-4_learned_lrcd1_audit"],
    "runs_phase1_vitb": [
        "baseline_vitb_576_2xldec_lrcd1",
        "eodt_vitb_576_l2-3_selection_lrcd1_audit",
        "eodt_vitb_576_l2-3_learned_lrcd1_audit",
    ],
    "runs_phase1_groupdetr": ["baseline_medium_win_gd13_lrcd1", "rfdetr_medium_gd1"],
}
# the ten runs of phase 2 (EODT_SPEC.md §9.2), by backbone; the inputs and the second seed of EoDT-B apart
PHASE_2_GROUPS = {
    "runs_phase2_vitb": [
        "baseline_vitb_576_2xldec_lrcd1_ep18",
        "eodt_vitb_576_l2-3_selection_lrcd1_audit_ep18",
        "eodt_vitb_576_l2-4_selection_lrcd1_audit",
    ],
    "runs_phase2_vitl": [
        "baseline_vitl_576_2xldec_lrcd1_ep18",
        "eodt_vitl_576_l2-4_selection_lrcd1_audit_ep18",
        "eodt_vitl_576_l2-6_selection_lrcd1_audit",
    ],
    "runs_phase2_vitb_input_seed": [
        "eodt_vitb_504p14_l2-3_selection_lrcd1_audit",
        "eodt_vitb_720p20_l2-3_selection_lrcd1_audit",
        "eodt_vitb_880p20_l2-3_selection_lrcd1_audit",
        "eodt_vitb_576_l2-3_selection_lrcd1_audit_seed1",
    ],
}
needs_coco_mini = pytest.mark.skipif(not COCO_MINI.exists(), reason=f"{COCO_MINI} not found")


@pytest.fixture(autouse=True)
def _repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The paths of the YAML files are relative to the repository, where the scripts run."""
    monkeypatch.chdir(ROOT)


def _content(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write(tmp_path: Path, content: dict[str, Any], name: str = "eval.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def test_leonardo_yaml() -> None:
    """The published Medium in bf16 and fp32, and the trained baseline from the last_ema.pth of its run, in bf16."""
    config = load_eval_config(LEONARDO_YAML)
    run = _content(RUN_YAML)["model"]["train_config"]["init_args"]

    assert config.run_yaml == "configs/baseline/baseline_medium_win_lrcd1.yaml"
    assert config.dataset_dir == run["dataset_dir"]
    assert config.devices == 1 and config.num_workers == run["num_workers"]
    assert config.official_max_dets == [100, 500]
    medium, baseline = config.models
    assert (medium.name, medium.published, medium.precisions) == ("rfdetr_medium", "medium", ["bf16", "fp32"])
    assert medium.experiment_yaml is None and medium.checkpoint is None
    assert baseline.experiment_yaml == config.run_yaml and baseline.precisions == ["bf16"]
    assert baseline.checkpoint == f"{run['output_dir']}/last_ema.pth"


def test_local_yaml() -> None:
    """The local copy differs from the Leonardo file only in data, workers and models (Medium in fp32)."""
    local, leonardo = _content(LOCAL_YAML), _content(LEONARDO_YAML)

    assert {key for key in leonardo if local[key] != leonardo[key]} == {"dataset_dir", "num_workers", "models"}
    assert local["models"] == [{**leonardo["models"][0], "precisions": ["fp32"]}]
    load_eval_config(LOCAL_YAML)


@pytest.mark.parametrize(
    ("group", "expected"), [*RUN_GROUPS.items(), *PHASE_1_GROUPS.items(), *PHASE_2_GROUPS.items()]
)
def test_yamls_of_the_runs(group: str, expected: list[str]) -> None:
    """Each run from the last_ema.pth in the output_dir of its own YAML, in bf16 with maxDets 100.

    Data, workers and run_yaml are those of rfdetr_medium_val2017.yaml, the check of the evaluation.
    """
    check = load_eval_config(LEONARDO_YAML)
    config = load_eval_config(EVAL_DIR / f"{group}.yaml")

    assert (config.run_yaml, config.dataset_dir) == (check.run_yaml, check.dataset_dir)
    assert (config.devices, config.num_workers, config.official_max_dets) == (1, check.num_workers, [100])
    assert [model.name for model in config.models] == expected
    for model in config.models:
        folder = "eodt" if model.name.startswith("eodt") else "baseline"
        assert model.experiment_yaml == f"configs/{folder}/{model.name}.yaml"
        output_dir = _content(ROOT / model.experiment_yaml)["model"]["train_config"]["init_args"]["output_dir"]
        assert model.checkpoint == f"{output_dir}/last_ema.pth"
        assert model.published is None and model.precisions == ["bf16"]


def test_every_run_is_evaluated_once() -> None:
    """The jobs cover the 9 main runs, the 9 of phase 1 and the 10 of phase 2, each run in one file.

    baseline_medium_win_lrcd1 is already in rfdetr_medium_val2017.yaml (job 65532184).
    """
    main = [name for group in RUN_GROUPS.values() for name in group]
    phase_1 = [name for group in PHASE_1_GROUPS.values() for name in group]

    assert len(main) == len(set(main)) == 9 and "baseline_medium_win_lrcd1" not in main
    assert sorted(phase_1) == sorted(Path(name).stem for name in RUNS_OF_PHASE_1) and len(phase_1) == 9
    phase_2 = [name for group in PHASE_2_GROUPS.values() for name in group]
    assert phase_2 == [Path(name).stem for name in RUNS_OF_PHASE_2] and len(phase_2) == 10


def test_yaml_of_medium_gd13() -> None:
    """RF-DETR Medium as published with Group DETR: from the last_ema.pth of its run, in bf16 with maxDets 100.

    Data, workers and run_yaml are those of the other runs' jobs.
    """
    check = load_eval_config(EVAL_DIR / "runs_vits.yaml")
    config = load_eval_config(EVAL_DIR / "runs_medium_gd13.yaml")

    assert (config.run_yaml, config.dataset_dir) == (check.run_yaml, check.dataset_dir)
    assert (config.devices, config.num_workers, config.official_max_dets) == (1, check.num_workers, [100])
    (model,) = config.models
    assert model.name == "rfdetr_medium_gd13" and model.experiment_yaml == "configs/baseline/rfdetr_medium_gd13.yaml"
    output_dir = _content(ROOT / model.experiment_yaml)["model"]["train_config"]["init_args"]["output_dir"]
    assert model.checkpoint == f"{output_dir}/last_ema.pth"
    assert model.published is None and model.precisions == ["bf16"]
    assert load_configs(model.experiment_yaml)[0].group_detr == 13


def test_yaml_of_vitl_learned() -> None:
    """EoDT-L with learned queries (recipe lrcd1): from the last_ema.pth of its run, in bf16 and fp32 with maxDets 100.

    Data, workers and run_yaml are those of the other runs' jobs.
    """
    check = load_eval_config(EVAL_DIR / "runs_vitl.yaml")
    config = load_eval_config(EVAL_DIR / "runs_vitl_learned.yaml")

    assert (config.run_yaml, config.dataset_dir) == (check.run_yaml, check.dataset_dir)
    assert (config.devices, config.num_workers, config.official_max_dets) == (1, check.num_workers, [100])
    (model,) = config.models
    assert model.name == "eodt_vitl_576_l2-4_learned_lrcd1"
    assert model.experiment_yaml == "configs/eodt/eodt_vitl_576_l2-4_learned_lrcd1.yaml"
    output_dir = _content(ROOT / model.experiment_yaml)["model"]["train_config"]["init_args"]["output_dir"]
    assert model.checkpoint == f"{output_dir}/last_ema.pth"
    assert model.published is None and model.precisions == ["bf16", "fp32"]
    assert load_configs(model.experiment_yaml)[0].query_mode == "learned"


def test_yaml_of_vitl_selection_fp32() -> None:
    """EoDT-L selection (recipe lrcd1), control of D7 of the audit: in bf16 and fp32 as EoDT-L learned.

    The same file as runs_vitl_learned.yaml but for the model, from the last_ema.pth of its run.
    """
    learned = load_eval_config(EVAL_DIR / "runs_vitl_learned.yaml")
    config = load_eval_config(EVAL_DIR / "runs_vitl_selection_fp32.yaml")

    assert (config.run_yaml, config.dataset_dir) == (learned.run_yaml, learned.dataset_dir)
    assert (config.devices, config.num_workers, config.official_max_dets) == (1, learned.num_workers, [100])
    (model,) = config.models
    assert model.name == "eodt_vitl_576_l2-4_selection_lrcd1"
    assert model.experiment_yaml == "configs/eodt/eodt_vitl_576_l2-4_selection_lrcd1.yaml"
    output_dir = _content(ROOT / model.experiment_yaml)["model"]["train_config"]["init_args"]["output_dir"]
    assert model.checkpoint == f"{output_dir}/last_ema.pth"
    assert model.published is None and model.precisions == ["bf16", "fp32"]
    assert load_configs(model.experiment_yaml)[0].query_mode == "selection"


@pytest.mark.parametrize("path", sorted(EVAL_DIR.glob("*.yaml")), ids=lambda path: path.stem)
def test_every_model_is_evaluated_as_in_its_run(path: Path) -> None:
    """A trained model has the evaluation settings of run_yaml in its own YAML, and is evaluated in the run's precision.

    So one run_yaml per file evaluates every run as its own validation did; a future run with other settings fails here.
    """
    config = load_eval_config(path)
    reference = load_configs(config.run_yaml)[1]
    for model in config.models:
        if model.experiment_yaml is None:
            continue
        run = load_configs(model.experiment_yaml)[1]
        for key in (*published_eval._EVAL_SETTINGS, "eval_base_model", "eval_interval", "log_per_class_metrics"):
            assert getattr(run, key) == getattr(reference, key), (model.name, key)
        assert ("bf16" if run.amp_dtype == "bf16" else "fp32") in model.precisions, model.name


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: c.update(extra=1), "extra"),
        (lambda c: c.pop("official_max_dets"), "official_max_dets"),
        (lambda c: c["models"][0].update(experiment_yaml="x.yaml"), "either published or experiment_yaml"),
        (lambda c: c["models"][0].update(published="huge"), "published must be one of"),
        (lambda c: c["models"][0].update(checkpoint="x.pth"), "a checkpoint goes with experiment_yaml"),
        (lambda c: c["models"][1].update(checkpoint=None), "a checkpoint goes with experiment_yaml"),
        (lambda c: c["models"][0].update(precisions=["bf16", "bf16"]), "without repetitions"),
        (lambda c: c["models"][0].update(precisions=["fp16"]), "precisions"),
        (lambda c: c["models"][1].update(name="rfdetr_medium"), "distinct names"),
        (lambda c: c.update(devices=2), "devices must be 1"),
    ],
)
def test_yaml_errors(tmp_path: Path, change: Any, message: str) -> None:
    """A key unknown or missing, two sources, a checkpoint in the wrong place or a repeated name are errors."""
    content = _content(LEONARDO_YAML)
    change(content)

    with pytest.raises(ValueError, match=message):
        load_eval_config(_write(tmp_path, content))


def test_duplicate_key(tmp_path: Path) -> None:
    """A key written twice is an error, not the last value."""
    path = tmp_path / "eval.yaml"
    path.write_text(LEONARDO_YAML.read_text(encoding="utf-8") + "devices: 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate key"):
        load_eval_config(path)


@pytest.mark.parametrize("precision, amp_dtype", [("bf16", "bf16"), ("fp32", None)])
def test_eval_train_config_keeps_the_run(tmp_path: Path, precision: str, amp_dtype: str | None) -> None:
    """Only data folder, output, precision, devices, workers and W&B differ from the run; the evaluation is its own."""
    config = load_eval_config(LEONARDO_YAML)
    run = load_configs(RUN_YAML)[1]

    train_config = eval_train_config(config, precision, tmp_path)

    changed = {key for key, value in train_config.model_dump().items() if value != run.model_dump()[key]}
    assert changed <= set(EVAL_CHANGES)
    assert train_config.amp_dtype == amp_dtype
    assert train_config.devices == 1 and train_config.num_nodes == 1 and train_config.wandb is False
    for key in ("dataset_file", "multi_scale", "square_resize_div_64", "augmentation_backend", "eval_backend"):
        assert getattr(train_config, key) == getattr(run, key), key
    assert train_config.eval_max_dets == 100 and train_config.batch_size == run.batch_size
    assert train_config.dataset_dir == TrainConfig(dataset_dir=config.dataset_dir).dataset_dir


def test_published_medium_is_the_baseline_architecture() -> None:
    """The published Medium and our baseline share input, ViT, projector, decoder and head; only the registers differ."""
    published = published_config("medium")
    baseline = load_configs(RUN_YAML)[0]

    for field in (
        "resolution",
        "patch_size",
        "positional_encoding_size",
        "num_windows",
        "out_feature_indexes",
        "projector_scale",
        "hidden_dim",
        "dec_layers",
        "sa_nheads",
        "ca_nheads",
        "dec_n_points",
        "num_queries",
        "num_select",
        "group_detr",
        "num_classes",
    ):
        assert getattr(published, field) == getattr(baseline, field), field
    assert (published.encoder, baseline.encoder) == ("dinov2_windowed_small", "dinov2_registers_windowed_small")


def _fake_published_checkpoint(path: Path, class_logits: int = 91) -> None:
    """Save a Medium with 13 groups of queries and random weights, with ``args`` as in ``rf-detr-medium.pth``."""
    config = published_config("medium").model_copy(update={"group_detr": 13, "pretrain_weights": str(path)})
    model = build_model_from_config(config)  # with pretrain_weights set, DINOv2 is not downloaded
    if class_logits != 91:
        model.reinitialize_detection_head(class_logits)
    weights = model.state_dict()
    del weights["_kp_active_mask"]  # derived from the configuration, absent from RF-DETR's files
    torch.save({"model": weights, "args": {"num_classes": 2, "num_queries": 300, "group_detr": 13}, "epoch": 8}, path)


def _load_as_published(path: Path) -> tuple[nn.Module, Any]:
    """The two calls of ``build_model_with_weights`` for a published model, with another weight file."""
    config = published_config("medium").model_copy(update={"pretrain_weights": str(path)})
    model = build_model_from_config(config)
    load_pretrain_weights(model, config)
    return model, config


def test_check_published_weights(tmp_path: Path) -> None:
    """The model holds the first group of the checkpoint, 91 logits, and the other groups are left out."""
    path = tmp_path / "fake.pth"
    _fake_published_checkpoint(path)
    model, config = _load_as_published(path)

    info = check_published_weights(model, config)

    assert info["class_logits"] == 91 and config.num_classes == 90
    assert info["tensors_checked"] == len(set(model.state_dict()) - {"_kp_active_mask"})
    # 12 groups after the first, 12 keys each: weight and bias of enc_output, enc_output_norm, enc_out_class_embed
    # and of the 3 layers of enc_out_bbox_embed
    assert info["other_group_keys_left_out"] == 12 * 12
    assert info["epoch"] == 8 and info["args"]["num_classes"] == 2 and info["args"]["group_detr"] == 13
    assert info["weights"] == "unknown"  # not one of RF-DETR's files


def test_check_published_weights_fails(tmp_path: Path) -> None:
    """A tensor of the model different from the checkpoint, or a head that is not 91 logits, is an error."""
    path = tmp_path / "fake.pth"
    _fake_published_checkpoint(path)
    model, config = _load_as_published(path)
    with torch.no_grad():
        model.transformer.decoder.layers[0].linear1.bias.add_(1.0)

    with pytest.raises(ValueError, match="different"):
        check_published_weights(model, config)

    _fake_published_checkpoint(path, class_logits=92)
    with pytest.raises(ValueError, match="92 class logits"):
        check_published_weights(*_load_as_published(path))


@needs_coco_mini
def test_class_ids_are_coco_ids(tmp_path: Path) -> None:
    """The val labels are the category ids of the annotation file, not remapped, all with a logit among 91."""
    config = load_eval_config(LOCAL_YAML)
    datamodule = RFDETRDataModule(published_config("medium"), eval_train_config(config, "fp32", tmp_path))
    datamodule.setup("validate")
    dataset = datamodule.val_dataloader().dataset

    info = check_class_ids(dataset, 91)

    category_ids = set(dataset.coco.cats)
    annotated = {annotation["category_id"] for annotation in dataset.coco.dataset["annotations"]}
    labels = {int(label) for index in range(len(dataset)) for label in dataset[index][1]["labels"]}
    assert labels == annotated and labels <= category_ids
    assert info["labels"] == "raw COCO category ids" and info["max_category_id"] == max(category_ids) == 90
    with pytest.raises(ValueError, match="has no logit"):
        check_class_ids(dataset, 90)
    dataset.label2cat = {0: 1}
    with pytest.raises(ValueError, match="remaps"):
        check_class_ids(dataset, 91)


def test_detection_limit_is_per_image_and_class() -> None:
    """With eval_max_dets 100, 150 wrong detections of class 1 do not push out a right detection of class 2.

    The limit holds per pair (image, class), as in pycocotools (EODT_SPEC.md §6): of the 300 detections that
    PostProcess keeps per image none is cut, unless more than 100 of them have the same class.
    """
    run = load_configs(RUN_YAML)[1]
    target = {"boxes": torch.tensor([[10.0, 10, 50, 50], [200, 200, 260, 260]]), "labels": torch.tensor([2, 1])}
    wrong = torch.tensor([[300.0, 300, 320, 320]]) + torch.arange(150.0)[:, None]
    prediction = {
        "boxes": torch.cat([wrong, torch.tensor([[10.0, 10, 50, 50]])]),
        "scores": torch.cat([torch.full((150,), 0.9), torch.tensor([0.5])]),
        "labels": torch.cat([torch.ones(150, dtype=torch.long), torch.tensor([2])]),
    }
    metric = OnePassCocoMeanAveragePrecision(
        iou_type="bbox",
        max_detection_thresholds=[1, 10, run.eval_max_dets],
        backend=run.eval_backend,
        class_metrics=True,
        sync_on_compute=False,
    )

    metric.update([prediction], [target])
    result = metric.compute()

    assert result["classes"].tolist() == [1, 2]
    assert result["map_per_class"].tolist() == [0.0, 1.0]


class _GroundTruthModel(nn.Module):
    """Return, batch after batch, the ground truth as predictions (query j is object j, with logit +10).

    As in ``test_coco_eval_sizes.py``, on the device of the input, with the ``class_embed`` that the checks read.
    """

    def __init__(self, targets: list[list[dict[str, Tensor]]], num_queries: int, num_classes: int) -> None:
        super().__init__()
        self.class_embed = nn.Linear(1, num_classes)
        self.outputs: deque[dict[str, Tensor]] = deque()
        for batch in targets:
            logits = torch.full((len(batch), num_queries, num_classes), -10.0)
            boxes = torch.tensor([0.5, 0.5, 0.1, 0.1]).repeat(len(batch), num_queries, 1)
            for image, target in enumerate(batch):
                num_objects = len(target["labels"])
                logits[image, torch.arange(num_objects), target["labels"]] = 10.0
                boxes[image, :num_objects] = target["boxes"]
            self.outputs.append({"pred_logits": logits, "pred_boxes": boxes})

    def forward(self, samples: Any, targets: Any = None) -> dict[str, Tensor]:
        return {key: value.to(samples.tensors.device) for key, value in self.outputs.popleft().items()}


@needs_coco_mini
def test_run_on_coco_mini_with_the_ground_truth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole evaluation of a trained model: every protocol gives 1 with the ground truth, the record is complete.

    The official protocol reads the annotation file, with crowd regions and segmentation areas, and gets the boxes in
    xyxy from PostProcess and the labels as COCO ids: with a mistake in either it would not give 1.
    """
    checkpoint = tmp_path / "last_ema.pth"
    torch.save({"model": {}, "epoch": 11}, checkpoint)
    content = _content(LOCAL_YAML)
    content["models"] = [
        {
            "name": "ground_truth",
            "published": None,
            "experiment_yaml": str(RUN_YAML),
            "checkpoint": str(checkpoint),
            "precisions": ["fp32"],
        }
    ]
    config = EvalConfig(**content)
    model_config = load_configs(RUN_YAML)[0]
    datamodule = RFDETRDataModule(model_config, eval_train_config(config, "fp32", tmp_path))
    datamodule.setup("validate")
    targets = [
        datamodule.transfer_batch_to_device(batch, torch.device("cpu"), 0)[1] for batch in datamodule.val_dataloader()
    ]
    built: dict[str, Any] = {}

    def build(**source: Any) -> tuple[nn.Module, Any]:
        built.update(source)
        return _GroundTruthModel(targets, model_config.num_queries, model_config.num_classes + 1), model_config

    monkeypatch.setattr(published_eval, "build_model_with_weights", build)

    record = run_evaluation(config, tmp_path / "out" / "eval.json")

    assert built == {"model_yaml": str(RUN_YAML), "checkpoint": str(checkpoint), "published": None}
    assert (tmp_path / "out" / "eval.json").exists()
    model = record["models"]["ground_truth"]
    assert model["weights"]["epoch"] == 11 and model["num_select"] == 300
    result = model["results"]["fp32"]
    assert result["num_images"] == 20 and result["input_shape"][-2:] == [576, 576]
    assert result["trainer_precision"] == "32-true" and result["float32_matmul_precision"] == "high"
    assert result["class_ids"]["labels"] == "raw COCO category ids"
    for protocol in ("ours", "official_100", "official_500"):
        for key in ("mAP_50_95", "mAP_50", "mAP_75"):
            assert result[protocol][key] == pytest.approx(1.0), (protocol, key)
    assert result["official_100"]["predictions_without_coco_category"] > 0  # logits of ids without a category
    assert record["protocol"]["eval_settings"]["eval_max_dets"] == 100


def _local_config(models: list[dict[str, Any]]) -> EvalConfig:
    """The local settings (coco_mini, no worker) with the run_yaml of Leonardo, maxDets 100, and the given models."""
    content = _content(LOCAL_YAML)
    assert content["run_yaml"] == _content(LEONARDO_YAML)["run_yaml"]
    return EvalConfig(**{**content, "official_max_dets": [100], "models": models})


def _trained_entry(name: str, checkpoint: Path) -> dict[str, Any]:
    """A model of configs/eodt or configs/baseline from a checkpoint, in fp32: the GTX 1650 has no native bf16."""
    folder = "eodt" if name.startswith("eodt") else "baseline"
    return {
        "name": name,
        "published": None,
        "experiment_yaml": f"configs/{folder}/{name}.yaml",
        "checkpoint": str(checkpoint),
        "precisions": ["fp32"],
    }


@needs_coco_mini
@pytest.mark.parametrize(
    "name",
    [
        "eodt_vits_576_l2-3_selection_lrcd1",
        "eodt_vits_576_l2-3_learned_lrcd1",
        "baseline_medium_win_gd13_lrcd1",
        pytest.param("rfdetr_table7_2xl_upperbound", marks=pytest.mark.gpu),  # slow on the CPU
        pytest.param("rfdetr_table7_max_upperbound", marks=pytest.mark.gpu),
    ],
)
def test_pipeline_of_a_run_without_trained_weights(tmp_path: Path, name: str) -> None:
    """EoDT, the baseline with Group DETR and the upper bounds go through the evaluation of their job, on coco_mini.

    The checkpoint holds the weights of a model just built from the YAML, so loading is strict as on Leonardo; the
    metrics of an untrained model only have to be valid numbers. The input is the square of the model's resolution
    (576, or 880 and 828 for the upper bounds), which comes from its model_config, not from run_yaml.
    """
    model_config = load_configs(f"configs/{'eodt' if name.startswith('eodt') else 'baseline'}/{name}.yaml")[0]
    checkpoint = tmp_path / "last_ema.pth"
    torch.save({"model": build_model_from_config(model_config).state_dict()}, checkpoint)

    record = run_evaluation(_local_config([_trained_entry(name, checkpoint)]), tmp_path / "out" / f"{name}.json")

    model = record["models"][name]
    assert "error" not in model, model.get("error")
    result = model["results"]["fp32"]
    assert result["num_images"] == 20 and result["trainer_precision"] == "32-true"
    assert result["input_shape"][-2:] == [model_config.resolution] * 2
    assert model["model_config"]["resolution"] == model_config.resolution
    for protocol in ("ours", "official_100"):
        assert all(-1.0 <= value <= 1.0 for key, value in result[protocol].items() if key.startswith("mAP")), protocol
    assert "official_500" not in result


def _cli() -> Any:
    """The module of scripts/eodt/evaluate_published.py."""
    path = ROOT / "scripts" / "eodt" / "evaluate_published.py"
    spec = importlib.util.spec_from_file_location("evaluate_published", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_coco_mini
def test_a_failed_model_does_not_stop_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing checkpoint is recorded as an error, the models before and after it are evaluated, and printed.

    The check of the weights prints "ours" mAP 50:95 with 4 decimals, as val/mAP_50_95 in metrics.csv.
    """
    present = tmp_path / "present.pth"
    torch.save({"model": {}, "epoch": 11}, present)
    missing = tmp_path / "missing" / "last_ema.pth"
    config = _local_config(
        [
            {**_trained_entry("baseline_medium_win_lrcd1", present), "name": "first"},
            {**_trained_entry("baseline_medium_win_lrcd1", missing), "name": "second"},
            {**_trained_entry("baseline_medium_win_lrcd1", present), "name": "third"},
        ]
    )
    model_config = load_configs(RUN_YAML)[0]
    datamodule = RFDETRDataModule(model_config, eval_train_config(config, "fp32", tmp_path))
    datamodule.setup("validate")
    targets = [
        datamodule.transfer_batch_to_device(batch, torch.device("cpu"), 0)[1] for batch in datamodule.val_dataloader()
    ]
    real_build = published_eval.build_model_with_weights

    def build(**source: Any) -> tuple[nn.Module, Any]:
        if source["checkpoint"] == str(missing):
            return real_build(**source)  # builds the baseline, then load_checkpoint fails
        return _GroundTruthModel(targets, model_config.num_queries, model_config.num_classes + 1), model_config

    monkeypatch.setattr(published_eval, "build_model_with_weights", build)

    record = run_evaluation(config, tmp_path / "out" / "eval.json")
    _cli().print_record(record)

    assert record["models"]["second"]["error"].startswith("FileNotFoundError")
    for name in ("first", "third"):
        assert record["models"][name]["results"]["fp32"]["ours"]["mAP_50_95"] == pytest.approx(1.0)
    printed = capsys.readouterr().out
    assert "second                               ERROR FileNotFoundError" in printed
    assert "first                                fp32           1.0000          1.0000" in printed
