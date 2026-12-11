# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Convert a weight file of EoDT trained before D5 (timm's ViT) to RF-DETR's DINOv2 class (audit of 07/12/2026).

The runs of EoDT trained up to commit 563efa0a have timm's ViT; the code of EoDT now has RF-DETR's DINOv2 class of the
baselines, and loads their weights only after this conversion. It converts the weight files that RF-DETR writes
(``last_ema.pth``, ``last.pth``, ``checkpoint_best_*.pth``), not the ``.ckpt`` files to resume training; the source is
not changed and the destination must not exist. From the code folder, on the login node::

    python scripts/eodt/convert_checkpoint.py <run>/last_ema.pth <run>/last_ema_rfdetr_vit.pth

The runs with ``selection`` queries are evaluated at commit ad16dd91: from D1 the L2 blocks add ``query_pos`` in a
different way, so a converted ``selection`` checkpoint loads but computes something else (``learned`` is not affected).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rfdetr.models.eodt.convert_checkpoint import convert_checkpoint


def main() -> None:
    """Convert one file and check that it loads strictly into the new EoDT."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="weight file of EoDT with timm's ViT")
    parser.add_argument("destination", type=Path, help="converted file, which must not exist")
    args = parser.parse_args()

    convert_checkpoint(args.source, args.destination)
    print(f"{args.source} -> {args.destination}: converted, loads strictly into EoDT")


if __name__ == "__main__":
    main()
