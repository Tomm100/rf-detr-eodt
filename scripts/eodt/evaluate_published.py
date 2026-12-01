# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Evaluate RF-DETR's published checkpoints and our trained ones on COCO val2017, without training.

Every model of a YAML file of ``configs/eval/`` goes through the validation of our runs (``ours``) and through
RF-DETR's ``CocoEvaluator`` on the annotation file (``official_<maxDets>``), on the same predictions::

    python scripts/eodt/evaluate_published.py configs/eval/rfdetr_medium_val2017.yaml --output <job>/eval.json

On Leonardo ``scripts/leonardo/eval_published.sh configs/eval/<file>.yaml`` runs it in the debug queue. It prints,
for every model and precision, mAP 50:95, AP50, AP75, AP small, medium and large of each protocol; the check of the
weights ("ours" mAP 50:95 with 4 decimals, to compare with ``val/mAP_50_95`` of the last epoch in ``metrics.csv``);
and the official AP of a few classes as a check of the class ids. A model that fails is printed as ``ERROR`` and the
command exits with an error after evaluating the others.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from rfdetr.models.eodt.published_eval import OFFICIAL_KEYS, load_eval_config, run_evaluation

# COCO category ids printed as a check of the class ids: a shift of one id would leave them near 0
CHECK_CLASSES = {"person": 1, "car": 3, "dog": 18, "pizza": 59}


def print_record(record: dict[str, Any]) -> None:
    """Print the metrics of every model, precision and protocol, the check of the weights, then the details.

    The check of the weights puts "ours" mAP 50:95 as a fraction with 4 decimals, as ``val/mAP_50_95`` in the
    ``metrics.csv`` of a run: with the checkpoint of the last epoch the two must be equal.
    """
    models = {name: model for name, model in record["models"].items() if "error" not in model}
    print(f"{'model':<36} {'prec':<5} {'protocol':<13} " + " ".join(f"{key:>10}" for key in OFFICIAL_KEYS))
    for name, model in models.items():
        for precision, result in model["results"].items():
            for protocol in [key for key in result if key == "ours" or key.startswith("official_")]:
                values = " ".join(f"{100 * result[protocol][key]:10.1f}" for key in OFFICIAL_KEYS)
                print(f"{name:<36} {precision:<5} {protocol:<13} {values}")

    print("\nCheck of the weights: 'ours' must equal val/mAP_50_95 of the last epoch in the metrics.csv of the run")
    print(f"{'model':<36} {'prec':<5} {'ours mAP 50:95':>15} {'official':>15}  checkpoint")
    for name, model in record["models"].items():
        if "error" in model:
            print(f"{name:<36} ERROR {model['error']}")
            continue
        for precision, result in model["results"].items():
            official = next(key for key in result if key.startswith("official_"))
            print(
                f"{name:<36} {precision:<5} {result['ours']['mAP_50_95']:15.4f} {result[official]['mAP_50_95']:15.4f}"
                f"  {model['weights']['file']}"
            )

    for name, model in models.items():
        weights = model["weights"]
        print(f"\n{name}: {weights['file']} (md5 {weights['md5']}, epoch {weights['epoch']})")
        if "weights" in weights:  # published checkpoint
            print(f"  published weights: {weights['weights']}, from {weights['url']}; args {weights['args']}")
            print(
                f"  {weights['tensors_checked']} tensors equal to the checkpoint, {weights['class_logits']} class "
                f"logits, {weights['other_group_keys_left_out']} keys of the other groups of queries left out"
            )
        print(f"  num_select {model['num_select']} (top-k of PostProcess, no NMS)")
        for precision, result in model["results"].items():
            official = next(key for key in result if key.startswith("official_"))
            per_class = result[official]["AP_per_category_id"]
            classes = ", ".join(  # -1: no object of the class in the split
                f"{label} {100 * per_class[cid]:.1f}" if per_class[cid] >= 0 else f"{label} n/a"
                for label, cid in CHECK_CLASSES.items()
            )
            print(
                f"  {precision}: trainer {result['trainer_precision']} (fp32 matmul "
                f"{result['float32_matmul_precision']}), {result['num_images']} images, input "
                f"{result['input_shape']}; {official} AP of {classes}; "
                f"{result[official]['predictions_without_coco_category']} predictions without a COCO category"
            )
            print(f"  class ids: {result['class_ids']}")


def main() -> None:
    """Parse the command line, evaluate and print."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="YAML file of configs/eval/")
    parser.add_argument("--output", type=Path, required=True, help="JSON file of the record")
    args = parser.parse_args()
    record = run_evaluation(load_eval_config(args.config), args.output)
    print_record(record)
    print(f"\nrecord in {args.output}")
    failed = [name for name, model in record["models"].items() if "error" in model]
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
