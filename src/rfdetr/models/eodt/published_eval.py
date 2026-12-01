# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Evaluate RF-DETR's published checkpoints and our trained ones on COCO val2017, without training.

The check before attributing to the training the gap between our baseline with the architecture of RF-DETR Medium
(45.4 mAP, 12 epochs, COCO only) and the Medium of the paper (54.7, Table 2): the published ``rf-detr-medium.pth``
goes through the evaluation of our runs. Every model is evaluated with three protocols on the same predictions:

- ``ours``: the validation at the end of every epoch of our runs, ``trainer.validate`` with ``COCOEvalCallback``,
  with the evaluation settings of the ``train_config`` of a run YAML (``eval_max_dets``, backend, input pipeline);
- ``official_<N>``: RF-DETR's ``CocoEvaluator`` (pycocotools semantics, faster-coco-eval) on the annotation file of
  val2017, with ``maxDets`` N, as COCO's own evaluation: crowd regions are ignored and object sizes come from the
  segmentation areas. Our dataset drops the crowd annotations and our metric sizes objects by their box.

The settings live in a YAML file of ``configs/eval/`` (:class:`EvalConfig`); ``scripts/eodt/evaluate_published.py``
runs it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import traceback
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from pydantic import model_validator
from pytorch_lightning import Callback, LightningModule, Trainer
from torch import Tensor, nn

from rfdetr.assets.model_weights import ModelWeights
from rfdetr.config import BaseConfig, ModelConfig, TrainConfig
from rfdetr.evaluation.coco_eval import CocoEvaluator
from rfdetr.models.eodt.benchmark import PUBLISHED, build_model_with_weights, environment_info
from rfdetr.models.eodt.train import _native_bf16
from rfdetr.models.eodt.yaml_config import _UniqueKeyLoader, load_configs
from rfdetr.models.weights import _is_query_param
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.training.trainer import build_trainer
from rfdetr.utilities.io import _safe_torch_load

Precision = Literal["bf16", "fp32"]
# amp_dtype of TrainConfig and precision that build_trainer resolves on a GPU, for each precision of the YAML
AMP_DTYPE: dict[str, Literal["bf16"] | None] = {"bf16": "bf16", "fp32": None}
TRAINER_PRECISION = {"bf16": "bf16-mixed", "fp32": "32-true"}
# the only fields of the run's train_config that the evaluation changes: where the data are, how the job runs
EVAL_CHANGES = ("dataset_dir", "output_dir", "amp_dtype", "devices", "num_nodes", "strategy", "num_workers", "wandb")
# metrics of COCOEvalCallback (ours) and their names in the record
OURS_KEYS = {
    "mAP_50_95": "val/mAP_50_95",
    "mAP_50": "val/mAP_50",
    "mAP_75": "val/mAP_75",
    "mAP_small": "val/mAP_small",
    "mAP_medium": "val/mAP_medium",
    "mAP_large": "val/mAP_large",
    "mAR": "val/mAR",
}
# the evaluation settings that come from the run YAML, recorded with the results
_EVAL_SETTINGS = (
    "dataset_file",
    "multi_scale",
    "square_resize_div_64",
    "augmentation_backend",
    "eval_max_dets",
    "eval_backend",
    "batch_size",
    "eval_batch_size",
)
# the first entries of COCOeval.stats, in this order; stats[8] is the AR at the largest maxDets
OFFICIAL_KEYS = ("mAP_50_95", "mAP_50", "mAP_75", "mAP_small", "mAP_medium", "mAP_large")
# keys of the first stage of the groups of queries after the first: a checkpoint trained with Group DETR has them,
# a model built with one group does not
_OTHER_GROUPS = re.compile(r"transformer\.enc_(output|output_norm|out_class_embed|out_bbox_embed)\.[1-9]\d*\.")
# buffers that the model derives from its configuration, absent from the published files: the keypoint mask, which
# load_pretrain_weights also leaves to the configuration
_DERIVED_BUFFERS = frozenset({"_kp_active_mask"})


class EvalModel(BaseConfig):
    """One model to evaluate: a published checkpoint, or an experiment YAML with its trained checkpoint.

    Attributes:
        name: Name of the model in the record.
        published: A key of ``PUBLISHED`` (``benchmark.py``), or ``None``.
        experiment_yaml: An experiment YAML of ``configs/eodt`` or ``configs/baseline``, or ``None``.
        checkpoint: Trained weights of ``experiment_yaml`` (``.pth`` with a ``model`` key); ``None`` for a published
            model, which reads its own.
        precisions: The precisions of the evaluation, each a pass over val2017.
    """

    name: str
    published: str | None
    experiment_yaml: str | None
    checkpoint: str | None
    precisions: list[Precision]

    @model_validator(mode="after")
    def _check_source(self) -> EvalModel:
        """Exactly one source; a trained model needs its checkpoint; every precision at most once."""
        if (self.published is None) == (self.experiment_yaml is None):
            raise ValueError(f"{self.name}: give either published or experiment_yaml")
        if self.published is not None and self.published not in PUBLISHED:
            raise ValueError(f"{self.name}: published must be one of {list(PUBLISHED)}, got {self.published!r}")
        if (self.experiment_yaml is None) != (self.checkpoint is None):
            raise ValueError(f"{self.name}: a checkpoint goes with experiment_yaml, and only with it")
        if not self.precisions or len(set(self.precisions)) != len(self.precisions):
            raise ValueError(f"{self.name}: precisions must be non-empty and without repetitions")
        return self


class EvalConfig(BaseConfig):
    """Settings of an evaluation, read from a YAML file of ``configs/eval/``; every field is required.

    Attributes:
        run_yaml: The run YAML whose ``train_config`` gives the evaluation settings (``eval_max_dets``, backend,
            dataset, input pipeline, batch); only the fields of :data:`EVAL_CHANGES` change.
        dataset_dir: COCO folder with ``val2017/`` and ``annotations/``.
        devices: GPUs of the job; only 1, because the predictions of the official evaluation are collected on one
            process.
        num_workers: Worker processes of the image loader.
        official_max_dets: The ``maxDets`` of the official evaluations, one evaluation each.
        models: The models to evaluate, in order.
    """

    run_yaml: str
    dataset_dir: str
    devices: int
    num_workers: int
    official_max_dets: list[int]
    models: list[EvalModel]

    @model_validator(mode="after")
    def _check_names(self) -> EvalConfig:
        """One GPU; every model has its own name, and there is at least one."""
        if self.devices != 1:
            raise ValueError(f"devices must be 1: the predictions are collected on one process, got {self.devices}")
        names = [model.name for model in self.models]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"models must be non-empty with distinct names, got {names}")
        return self


def load_eval_config(path: str | Path) -> EvalConfig:
    """Read a YAML file of ``configs/eval/``; a key written twice, unknown or missing is an error."""
    return EvalConfig(**yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueKeyLoader))


def eval_train_config(config: EvalConfig, precision: Precision, output_dir: str | Path) -> TrainConfig:
    """Training configuration of the evaluation: the one of ``run_yaml``, with only :data:`EVAL_CHANGES` changed.

    Args:
        config: The settings of the evaluation.
        precision: ``"bf16"`` (autocast, as in our runs) or ``"fp32"``.
        output_dir: Folder of the record; the evaluation trainer writes nothing in it.
    """
    values = load_configs(config.run_yaml)[1].model_dump(mode="json")
    changes = {
        "dataset_dir": config.dataset_dir,
        "output_dir": str(output_dir),
        "amp_dtype": AMP_DTYPE[precision],
        "devices": config.devices,
        "num_nodes": 1,
        "strategy": "auto",
        "num_workers": config.num_workers,
        "wandb": False,
    }
    assert set(changes) == set(EVAL_CHANGES)
    return TrainConfig(**{**values, **changes})


def _md5(path: str | Path) -> str:
    """MD5 of a file."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def check_published_weights(model: nn.Module, model_config: ModelConfig) -> dict[str, Any]:
    """Check that the model holds the published checkpoint, tensor by tensor, and describe the checkpoint.

    The checkpoint has one class logit per COCO id (``num_classes + 1``) and ``group_detr`` groups of queries; the model
    has one group, so its queries are the rows of the first group and the first stages of the other groups are left
    out. ``args.num_classes`` of the published files is not reliable (2 in ``rf-detr-medium.pth``, whose head has 91
    logits): the loader reads the head itself.

    Args:
        model: The model after ``load_pretrain_weights``.
        model_config: Its configuration, after the loader.

    Returns:
        What identifies the checkpoint (file, MD5, URL, weights without EMA, epoch, ``args``) and what was checked.

    Raises:
        ValueError: If the head is not ``num_classes + 1`` logits, the loader changed ``num_classes``, a tensor of
            the model is missing or differs from the checkpoint, or the checkpoint has keys other than the other groups.
    """
    path = str(model_config.pretrain_weights)
    checkpoint = _safe_torch_load(path)
    weights = checkpoint["model"]
    logits = weights["class_embed.bias"].shape[0]
    if logits != model_config.num_classes + 1 or model.class_embed.out_features != logits:
        raise ValueError(
            f"{path}: {logits} class logits, model with {model.class_embed.out_features} and num_classes "
            f"{model_config.num_classes}: the class ids would not be the COCO ids"
        )
    state = model.state_dict()
    missing = sorted(set(state) - set(weights) - _DERIVED_BUFFERS)
    unexpected = sorted(name for name in set(weights) - set(state) if not _OTHER_GROUPS.match(name))
    different = []
    for name in sorted(set(state) & set(weights)):
        expected = weights[name][: state[name].shape[0]] if _is_query_param(name) else weights[name]
        if expected.shape != state[name].shape or not torch.equal(expected.to(state[name]), state[name]):
            different.append(name)
    if missing or unexpected or different:
        raise ValueError(f"{path}: missing {missing}, unexpected {unexpected}, different {different}")
    args = checkpoint.get("args")
    args = vars(args) if args is not None and not isinstance(args, dict) else (args or {})
    asset = ModelWeights.from_filename(os.path.basename(path))
    url = asset.url if asset else None
    return {
        "file": path,
        "md5": _md5(path),
        "url": url,
        # RF-DETR publishes checkpoint_best_regular.pth: the weights of the model, not of its EMA
        "weights": "regular (without EMA)" if url and url.endswith("checkpoint_best_regular.pth") else "unknown",
        "epoch": checkpoint.get("epoch"),
        "args": {key: args.get(key) for key in ("epochs", "num_classes", "group_detr", "num_queries", "resolution")},
        "class_logits": logits,
        "tensors_checked": len(set(state) & set(weights)),
        "other_group_keys_left_out": len(set(weights) - set(state)),
    }


def describe_trained_checkpoint(path: str | Path) -> dict[str, Any]:
    """What identifies a trained checkpoint of ours; ``load_checkpoint`` already loaded it strictly."""
    checkpoint = _safe_torch_load(path)
    return {"file": str(path), "md5": _md5(path), "epoch": checkpoint.get("epoch"), "strict_load": True}


def check_class_ids(dataset: Any, num_logits: int) -> dict[str, Any]:
    """Check that the labels of the val dataset are the raw COCO category ids, which index the class logits.

    Args:
        dataset: The val dataset of ``RFDETRDataModule`` (``CocoDetection``).
        num_logits: Class logits of the model.

    Returns:
        Number of categories, largest id, logits and the crowd annotations, which our dataset drops.

    Raises:
        ValueError: If the dataset remaps the ids, or an id has no logit.
    """
    if getattr(dataset, "label2cat", None) is not None:
        raise ValueError("the dataset remaps the COCO category ids: they would not index the logits of the checkpoint")
    category_ids = sorted(dataset.coco.cats)
    if category_ids[-1] >= num_logits:
        raise ValueError(f"category id {category_ids[-1]} has no logit among {num_logits}")
    annotations = dataset.coco.dataset["annotations"]
    return {
        "labels": "raw COCO category ids",
        "categories": len(category_ids),
        "max_category_id": category_ids[-1],
        "class_logits": num_logits,
        "annotations": len(annotations),
        "crowd_annotations": sum(annotation.get("iscrowd", 0) for annotation in annotations),
    }


class PredictionCollector(Callback):
    """Keep the post-processed predictions of the validation, by image id, and the shape of the first input batch."""

    def __init__(self) -> None:
        self.predictions: dict[int, dict[str, Tensor]] = {}
        self.input_shape: list[int] | None = None

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Store the boxes (xyxy, pixels of the original image), scores and labels of every image of the batch."""
        if self.input_shape is None:
            self.input_shape = list(batch[0].tensors.shape)
        for result, target in zip(outputs["results"], outputs["targets"]):
            self.predictions[int(target["image_id"])] = {
                "boxes": result["boxes"].detach().float().cpu(),
                "scores": result["scores"].detach().float().cpu(),
                "labels": result["labels"].detach().cpu(),
            }


def official_coco_metrics(predictions: dict[int, dict[str, Tensor]], coco_gt: Any, max_dets: int) -> dict[str, Any]:
    """Evaluate predictions with RF-DETR's ``CocoEvaluator`` on the annotations of the dataset, as COCO does.

    Args:
        predictions: Per image id, ``boxes`` in absolute xyxy, ``scores`` and ``labels`` (COCO category ids).
        coco_gt: The COCO API object of the annotation file.
        max_dets: The largest ``maxDets``, at which the APs are read.

    Returns:
        AP 50:95, AP50, AP75, AP small, medium and large, AR, the AP per category id at IoU 50:95, and how many
        predictions have an id that is not a COCO category (``CocoEvaluator`` leaves them out).
    """
    evaluator = CocoEvaluator(coco_gt, ["bbox"], max_dets=max_dets, log_summary=False)
    evaluator.update(predictions)
    evaluator.accumulate()
    coco_eval = evaluator.coco_eval["bbox"]
    precision = coco_eval.eval["precision"]  # [IoU, recall, category, area, maxDets]
    per_class = {}
    for index, category_id in enumerate(coco_eval.params.catIds):
        values = precision[:, :, index, 0, -1]
        per_class[int(category_id)] = float(np.mean(values[values > -1])) if (values > -1).any() else -1.0
    category_ids = set(coco_gt.getCatIds())
    return {
        **{key: float(value) for key, value in zip(OFFICIAL_KEYS, coco_eval.stats)},
        "mAR": float(coco_eval.stats[8]),
        "AP_per_category_id": per_class,
        "predictions_without_coco_category": sum(
            label not in category_ids for prediction in predictions.values() for label in prediction["labels"].tolist()
        ),
    }


def evaluate_once(
    model: nn.Module, model_config: ModelConfig, train_config: TrainConfig, official_max_dets: list[int]
) -> dict[str, Any]:
    """One pass over val2017 with the validation of our runs, then the official evaluations of its predictions.

    Args:
        model: The model with its weights, forward of training (not ``export()``).
        model_config: Its configuration.
        train_config: From :func:`eval_train_config`.
        official_max_dets: The ``maxDets`` of the official evaluations.

    Returns:
        The metrics of every protocol, the checks of input and class ids, and the precision actually used.

    Raises:
        RuntimeError: If the trainer resolved another precision, bf16 is only emulated, or an image is missing.
    """
    module = RFDETRModelModule(model_config, train_config)  # criterion and PostProcess as in the runs
    module.model = model
    datamodule = RFDETRDataModule(model_config, train_config)
    datamodule.setup("validate")
    dataset = datamodule.val_dataloader().dataset
    classes = check_class_ids(dataset, model.class_embed.out_features)

    trainer = build_trainer(train_config, model_config, include_training_callbacks=False)
    precision = "bf16" if train_config.amp_dtype == "bf16" else "fp32"
    if trainer.precision != TRAINER_PRECISION[precision] or (precision == "bf16" and not _native_bf16()):
        raise RuntimeError(f"asked for {precision}, the trainer resolved {trainer.precision!r} (native bf16 needed)")
    collector = PredictionCollector()
    trainer.callbacks.append(collector)
    with warnings.catch_warnings():
        # the evaluation trainer has no logger, as in RFDETR.evaluate; the metrics come from the results
        warnings.filterwarnings("ignore", message=".*no logger configured.*")
        metrics = trainer.validate(module, datamodule, verbose=False)[0]

    if len(collector.predictions) != len(dataset):
        raise RuntimeError(f"predictions for {len(collector.predictions)} images out of {len(dataset)}")
    resolution = model_config.resolution
    if collector.input_shape is None or collector.input_shape[-2:] != [resolution, resolution]:
        raise RuntimeError(f"input {collector.input_shape}, expected a square of {resolution}")
    return {
        "ours": {key: float(metrics[name]) for key, name in OURS_KEYS.items()},
        **{f"official_{n}": official_coco_metrics(collector.predictions, dataset.coco, n) for n in official_max_dets},
        "trainer_precision": trainer.precision,
        # build_trainer sets "high": the fp32 pass runs its matrix multiplications in TF32 on an A100
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "num_images": len(collector.predictions),
        "input_shape": collector.input_shape,
        "class_ids": classes,
    }


def evaluate_model(entry: EvalModel, config: EvalConfig, output_dir: str | Path) -> dict[str, Any]:
    """Build one model as the latency benchmark does and evaluate it in every precision of its entry."""
    model, model_config = build_model_with_weights(
        model_yaml=entry.experiment_yaml, checkpoint=entry.checkpoint, published=entry.published
    )
    if entry.published is not None:
        weights = check_published_weights(model, model_config)
    else:
        weights = describe_trained_checkpoint(entry.checkpoint)
    record: dict[str, Any] = {
        "source": {"published": entry.published, "experiment_yaml": entry.experiment_yaml},
        "weights": weights,
        "model_config": model_config.model_dump(mode="json"),
        "num_select": model_config.num_select,  # detections per image kept by PostProcess (top-k, no NMS)
        "results": {},
    }
    for precision in entry.precisions:
        train_config = eval_train_config(config, precision, output_dir)
        record["results"][precision] = evaluate_once(model, model_config, train_config, config.official_max_dets)
    return record


def run_evaluation(config: EvalConfig, output: str | Path) -> dict[str, Any]:
    """Evaluate every model of the configuration; the record is rewritten after each model, as a JSON file.

    A model that fails (a checkpoint missing or that does not load strictly, for instance) gets ``{"error": ...}`` in
    the record, with the traceback printed, and the next model is evaluated: one job evaluates several models, and a
    failure must not cost the others.

    Args:
        config: The settings of the evaluation.
        output: The JSON file of the record.

    Returns:
        The record: protocol (the run's evaluation settings), one entry per model, environment.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    train_config = eval_train_config(config, config.models[0].precisions[0], output.parent)
    record: dict[str, Any] = {
        "protocol": {
            "config": config.model_dump(),
            "eval_settings": {key: getattr(train_config, key) for key in _EVAL_SETTINGS},
        },
        "models": {},
        "environment": environment_info("cuda" if torch.cuda.is_available() else "cpu"),
    }
    for entry in config.models:
        try:
            record["models"][entry.name] = evaluate_model(entry, config, output.parent)
        except Exception as error:  # noqa: BLE001 - recorded, and the command exits with an error at the end
            traceback.print_exc()
            record["models"][entry.name] = {"error": f"{type(error).__name__}: {error}"}
        output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
