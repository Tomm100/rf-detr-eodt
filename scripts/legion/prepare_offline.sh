#!/bin/bash
# Prepare Legion for the offline jobs of the latency benchmark (EODT_SPEC.md §6), as scripts/leonardo/prepare_offline.sh
# does for Leonardo. Run it ON THE LOGIN NODE, which has internet, after creating the conda environment:
#
#   bash scripts/legion/prepare_offline.sh
#
# It downloads into HF_HOME the DINOv2 weights of the models of the benchmark: the three sizes for EoDT and the
# baseline (Hugging Face facebook/dinov2-with-registers-*, read by RF-DETR's loader; timm's, the ViT of EoDT up to D5,
# only for scripts/eodt/vit_latency.py), DINOv2-B without registers
# for the architectures of Table 7 and DINOv2-S without registers for RF-DETR Medium as published, and checks that they
# load without internet as on a compute node; downloads RF-DETR's published checkpoints into RF_HOME and checks their
# MD5; checks that COCO val2017 is in ~/coco and creates the folder of the SLURM logs.
set -eo pipefail
source "$HOME/rf-detr-eodt/scripts/legion/env.sh"

mkdir -p "$WORK_DIR/runs/slurm"

SIZES="small base large"
for offline in 0 1; do  # download, then load from the cache only, as a compute node does
    HF_HUB_OFFLINE=$offline python - $SIZES <<'EOF'
import os
import sys

import timm

from rfdetr.models.eodt import load_native_dinov2

state = "loaded offline" if os.environ["HF_HUB_OFFLINE"] == "1" else "downloaded"
for size in sys.argv[1:]:
    name = f"vit_{size}_patch14_reg4_dinov2"
    timm.create_model(name, pretrained=True, num_classes=0)  # the ViT of EoDT up to D5: for vit_latency.py only
    print(f"{name}: {state}")
    load_native_dinov2(size)  # EoDT and baseline: RF-DETR's loader at patch 14, which also checks every key
    print(f"facebook/dinov2-with-registers-{size}: {state}")
load_native_dinov2("base", registers=False)  # architectures of Table 7: DINOv2-B without registers
print(f"facebook/dinov2-base: {state}")
load_native_dinov2("small", registers=False)  # RF-DETR Medium as published: DINOv2-S without registers
print(f"facebook/dinov2-small: {state}")
EOF
done

# RF-DETR's published checkpoints for the latency benchmark (EODT_SPEC.md §6) into RF_HOME (env.sh), with their MD5
mkdir -p "$RF_HOME"
python - <<'EOF'
import hashlib
import os

from rfdetr.assets.model_weights import ModelWeights, download_pretrain_weights
from rfdetr.models.eodt.benchmark import PUBLISHED, published_config

for name in PUBLISHED:
    path = published_config(name).pretrain_weights
    download_pretrain_weights(path)  # nothing to do if the file is already there
    with open(path, "rb") as file:
        md5 = hashlib.file_digest(file, "md5").hexdigest()
    if md5 != ModelWeights.from_filename(os.path.basename(path)).md5_hash:
        raise SystemExit(f"{path}: wrong MD5, delete the file and run this script again")
    print(f"RF-DETR {name}: {path}")
EOF

# COCO val2017 (§6): the benchmark reads only the validation split
python - <<'EOF'
from pathlib import Path

root = Path.home() / "coco"
annotations = (root / "annotations" / "instances_val2017.json").exists()
images = len(list((root / "val2017").glob("*.jpg")))
print(f"{root} val: {images} images (expected 5000), annotations {'found' if annotations else 'MISSING'}")
if images != 5000 or not annotations:
    raise SystemExit(f"{root}: the val split is not complete")
EOF
echo "Legion is ready for the offline jobs of the benchmark"
