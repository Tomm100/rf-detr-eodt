# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the latency benchmark (step 13 of EODT_SPEC.md §9, protocol of §6).

Covers:
- ``EoDT.export()``: the inference forward gives the final outputs of the training forward.
- Every model of the benchmark, as built for inference: the export forward gives the outputs of the eval forward,
  ``torch.compile`` (graph capture with the ``eager`` backend, ``fullgraph``) gives exactly the same outputs, and the
  MACs per component cover the total. The last check found the generator in RF-DETR's ``C2f.forward`` that Dynamo
  evaluated before extending the list.
- The published checkpoint with one group of queries gives the outputs of the one with 13 groups.
- ``count_macs`` counts the attention also on the CPU, where ``FlopCounterMode`` misses the fused SDPA.
- Trained weights load strictly; the YAML files of the protocols are the ones decided (the first, a100.yaml, and the
  one with the compiler settings of Niccolò, for A100 and H200, in bf16 and fp16); the settings of the compiler are
  applied and restored, and the keys of the new protocols exist in PyTorch 2.14; ``compare_results`` and the
  ``compare`` command apply the 2% criterion and fail a model not compiled, not in the precision of the protocol or
  with CUDA graphs skipped.
- A run on coco_mini writes a complete record, and a model that does not compile is measured without compiling. On the
  GPU: with CUDA graphs (Dynamo's ``cudagraphs`` backend, the CUDA graph trees of Inductor without triton) the graphs
  are recorded and replayed, the outputs are the eager ones and the check with the same top-Q holds; fp16 autocast;
  latency also with CUDA events.
- ``torch.topk`` can be imposed, also on a compiled model: the check of the compiled model with the same top-Q.
- ``scripts/leonardo/diagnose_compile.py`` runs its cases, compares them with eager mode and reports a failure without
  stopping; RF-DETR's original ``C2f.forward`` is compiled wrongly by Dynamo of PyTorch 2.6 and rightly by 2.14.
  Windows has no triton, so only the graph capture is tested here: what Inductor does is seen only on Leonardo.
- The models added for the latency only (the rings of the baselines on ViT-B and ViT-L, EoDT learned on ViT-B and
  ViT-L) differ from the YAML they copy only in the fields of their role.
- The architectures XL, 2XL and Max of RF-DETR's Table 7 hold the values of the table and give the parameters and the
  GFLOPs of the paper (Appendix E), from which their decoder was inferred; the same numbers on the Medium calibrate
  the comparison.
- EoDT for the latency only at other inputs and sizes (on ViT-B and ViT-L, ``selection`` and ``learned``: the input of
  the 2XL, 880 px at patch 20, and the latency map, one factor at a time) copies its 576 px YAML with only the fields of its
  factor and a coherent ``positional_encoding_size``, within the constraints of EoDT; at patch 14 and 20 the backbone
  holds the pretrained DINOv2 resampled as timm does, and the evaluation pipeline gives the input of the model. Built
  from their YAML by the test of every model of the benchmark, where the selection picks Q distinct patches.
"""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import timm
import torch
import torch._dynamo.config
import torch._inductor.config
import torch.nn.functional as F  # noqa: N812
import yaml
from packaging.version import Version
from timm.layers import resample_abs_pos_embed, resample_patch_embed
from torch import Tensor, nn

from rfdetr.config import RFDETRMediumConfig
from rfdetr.models.eodt import EoDT, EoDTBackbone, load_configs
from rfdetr.models.eodt.benchmark import (
    MAX_LATENCY_DIFF,
    PUBLISHED,
    BenchmarkConfig,
    _compiler_settings,
    _inference_context,
    _patched_topk,
    build_inference_model,
    compare_results,
    count_macs,
    count_params,
    load_benchmark_config,
    load_checkpoint,
    measure_latency,
    published_config,
    run_benchmark,
    val_images,
)
from rfdetr.models.lwdetr import build_model_from_config
from rfdetr.models.weights import load_pretrain_weights

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
COCO_MINI = Path("C:/dev/tesi/data/coco_mini")  # 20 val2017 images (see CLAUDE.md)
BENCHMARK_SCRIPT = ROOT / "scripts" / "eodt" / "benchmark.py"
DIAGNOSE_SCRIPT = ROOT / "scripts" / "leonardo" / "diagnose_compile.py"
VITS = "vit_small_patch14_reg4_dinov2"
MEDIUM_WEIGHTS = Path(str(published_config("medium").pretrain_weights))
needs_medium = pytest.mark.skipif(not MEDIUM_WEIGHTS.exists(), reason=f"{MEDIUM_WEIGHTS} not found")

MODEL_YAMLS = {
    "eodt_selection": CONFIGS / "eodt" / "eodt_vits_576_l2-3_selection.yaml",
    "eodt_learned": CONFIGS / "eodt" / "eodt_vits_576_l2-3_learned.yaml",
    "baseline_win": CONFIGS / "baseline" / "baseline_medium_win.yaml",
    "baseline_nowin": CONFIGS / "baseline" / "baseline_medium_nowin.yaml",
    "baseline_nowin_noproj": CONFIGS / "baseline" / "baseline_medium_nowin_noproj.yaml",
}


def _latency_only_eodt() -> dict[str, tuple[str, dict[str, int]]]:
    """EoDT for the latency only at other inputs and sizes: file name -> (576 px file it copies, model fields changed).

    On ViT-L (L2 = 4) and ViT-B (L2 = 3), with selection and learned queries: the input of the 2XL of Table 7 (880 px,
    patch 20) and the latency map, one factor at a time: L2, number of queries, resolution at patch 16, the same 1296
    tokens (36 x 36) at patch 14 and 20, whose positional_encoding_size stays the 36 of 576 px.
    """
    files = {}
    for vit, l2, l2_map in (("vitl", 4, (2, 3, 6)), ("vitb", 3, (2, 4, 6))):
        for mode in ("selection", "learned"):
            base = f"eodt_{vit}_576_l2-{l2}_{mode}"
            files[f"eodt_{vit}_880p20_l2-{l2}_{mode}"] = (
                base,
                {"resolution": 880, "patch_size": 20, "positional_encoding_size": 44},
            )
            for value in l2_map:
                files[f"eodt_{vit}_576_l2-{value}_{mode}"] = (base, {"num_l2_blocks": value})
            for value in (100, 200, 250):
                files[f"eodt_{vit}_576_l2-{l2}_q{value}_{mode}"] = (base, {"num_queries": value})
            for value in (512, 640, 704):
                files[f"eodt_{vit}_{value}_l2-{l2}_{mode}"] = (
                    base,
                    {"resolution": value, "positional_encoding_size": value // 16},
                )
            for value, patch in ((504, 14), (720, 20)):
                files[f"eodt_{vit}_{value}p{patch}_l2-{l2}_{mode}"] = (base, {"resolution": value, "patch_size": patch})
    return files


LATENCY_ONLY_EODT = _latency_only_eodt()
# The models of the benchmark without trained weights (EODT_SPEC.md §6): slow on the CPU
UNTRAINED_YAMLS = {
    "eodt_vitb": CONFIGS / "eodt" / "eodt_vitb_576_l2-3_selection.yaml",
    "eodt_vitb_learned": CONFIGS / "eodt" / "eodt_vitb_576_l2-3_learned.yaml",
    "eodt_vitl": CONFIGS / "eodt" / "eodt_vitl_576_l2-4_selection.yaml",
    "eodt_vitl_learned": CONFIGS / "eodt" / "eodt_vitl_576_l2-4_learned.yaml",
    "baseline_vitl_maxdec": CONFIGS / "baseline" / "baseline_vitl_576_maxdec_lrcd1.yaml",
    "baseline_vitl_maxdec_noproj": CONFIGS / "baseline" / "baseline_vitl_576_maxdec_noproj_lrcd1.yaml",
    "baseline_vitl_2xldec": CONFIGS / "baseline" / "baseline_vitl_576_2xldec_lrcd1.yaml",
    "baseline_vitl_2xldec_nowin": CONFIGS / "baseline" / "baseline_vitl_576_2xldec_nowin_lrcd1.yaml",
    "baseline_vitl_2xldec_nowin_noproj": CONFIGS / "baseline" / "baseline_vitl_576_2xldec_nowin_noproj_lrcd1.yaml",
    "baseline_vitb_2xldec": CONFIGS / "baseline" / "baseline_vitb_576_2xldec.yaml",
    "baseline_vitb_2xldec_nowin": CONFIGS / "baseline" / "baseline_vitb_576_2xldec_nowin.yaml",
    "baseline_vitb_2xldec_nowin_noproj": CONFIGS / "baseline" / "baseline_vitb_576_2xldec_nowin_noproj.yaml",
    "rfdetr_table7_xl": CONFIGS / "baseline" / "rfdetr_table7_xl.yaml",
    "rfdetr_table7_2xl": CONFIGS / "baseline" / "rfdetr_table7_2xl.yaml",
    "rfdetr_table7_max": CONFIGS / "baseline" / "rfdetr_table7_max.yaml",
    **{name: CONFIGS / "eodt" / f"{name}.yaml" for name in LATENCY_ONLY_EODT},
}
# Table 7 of RF-DETR (resolution, patch, windows, decoder layers) and the parameters (M, with 13 groups) and GFLOPs of
# Appendix E, from which the decoder that the table does not give was inferred (EODT_SPEC.md §6)
TABLE_7 = {
    "xl": (700, 20, 1, 5, 126.4, 299.3),
    "2xl": (880, 20, 2, 5, 126.9, 438.4),
    "max": (828, 12, 1, 6, 132.4, 1742.5),
}
_CASE_NAMES = (
    "first_stage",
    "proposals",
    "topk_gather",
    "reparam",
    "reparam_select",
    "reparam_chain",
    "reparam_chain_select",
    "sine_embedding",
    "eodt_queries",
    "eodt_selection",
    "eodt_learned",
    "baseline_transformer",
    "baseline_medium_win",
    "c2f_original",
    "proposals_original",
)
EODT_COMPONENTS = {"vit_l1", "vit_l2", "first_stage", "heads"}
LWDETR_COMPONENTS = {"vit", "projector", "first_stage", "decoder", "heads"}


def _image(resolution: int, seed: int = 0) -> Tensor:
    """Return a fixed random image ``[1, 3, R, R]``."""
    return torch.randn(1, 3, resolution, resolution, generator=torch.Generator().manual_seed(seed))


def _small_eodt(query_mode: str, seed: int = 0) -> EoDT:
    """Return a ViT-S EoDT at 224 px with 10 queries and a box head that is not zero."""
    torch.manual_seed(seed)
    model = EoDT(EoDTBackbone(VITS, 224, 16, 3, pretrained=False), 10, 91, query_mode=query_mode)
    nn.init.normal_(model.bbox_embed.layers[-1].weight, std=0.01)  # zero with selection: boxes would not depend on hs
    return model.eval()


@pytest.mark.parametrize("query_mode", ["learned", "selection"])
def test_eodt_forward_export_matches_forward(query_mode: str) -> None:
    """After ``export()`` EoDT returns ``(boxes, logits)`` of the last L2 block, as its training forward."""
    model = _small_eodt(query_mode)
    image = _image(224)

    with torch.no_grad():
        out = model(image)
        model.export()
        boxes, logits = model(image)

    torch.testing.assert_close(boxes, out["pred_boxes"])
    torch.testing.assert_close(logits, out["pred_logits"])


@pytest.mark.parametrize(
    "name", [*MODEL_YAMLS, *(pytest.param(name, marks=pytest.mark.gpu) for name in UNTRAINED_YAMLS)]
)
def test_inference_model(name: str) -> None:
    """The benchmarked model computes the eval forward, also when compiled, and its MACs per component add up.

    Built twice with the same seed: as for training (eval forward) and for the benchmark (``export()``). The export
    forward gets the top-Q ranking of the eval forward: the two compute in a different order, and at initialization
    two patches can have first-stage scores within 1e-6, which swaps their queries (baseline on ViT-L with the decoder
    of the Max without projector: patches 1118 and 1295, scores -3.0472500 and -3.0472507, positions 140 and 141).
    """
    path = {**MODEL_YAMLS, **UNTRAINED_YAMLS}[name]
    torch.manual_seed(0)
    model, model_config = build_inference_model(model_yaml=path)
    torch.manual_seed(0)
    reference = build_model_from_config(load_configs(path)[0]).eval()
    image = _image(model_config.resolution)

    with torch.no_grad():
        with _patched_topk() as ranking:
            out = reference(image)
        with _patched_topk(ranking[0] if ranking else None):  # no ranking with learned queries
            boxes, logits = model(image)
            torch._dynamo.reset()
            compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
            compiled_boxes, compiled_logits = compiled(image)
        torch._dynamo.reset()

    torch.testing.assert_close(boxes, out["pred_boxes"])
    torch.testing.assert_close(logits, out["pred_logits"])
    assert torch.equal(compiled_boxes, boxes)
    assert torch.equal(compiled_logits, logits)
    num_queries = model_config.num_queries
    assert boxes.shape == (1, num_queries, 4) and logits.shape == (1, num_queries, model_config.num_classes + 1)
    if isinstance(model, EoDT) and ranking:  # selection: Q distinct patches of the grid
        num_patches = (model_config.resolution // model_config.patch_size) ** 2
        assert ranking[0].shape == (1, num_queries) and int(ranking[0].max()) < num_patches
        assert ranking[0].unique().numel() == num_queries

    macs = count_macs(model, model_config.resolution)
    components = EODT_COMPONENTS if isinstance(model, EoDT) else LWDETR_COMPONENTS
    assert set(macs) == {"total", "other", *components}
    assert macs["other"] == 0
    first_stage_absent = isinstance(model, EoDT) and "learned" in name
    assert all(macs[key] > 0 for key in components - ({"first_stage"} if first_stage_absent else set()))
    assert macs["first_stage"] == 0 if first_stage_absent else macs["first_stage"] > 0


@needs_medium
def test_published_one_group_matches_thirteen() -> None:
    """With one group of queries the published Medium gives the outputs of the checkpoint's 13 groups, compiled too.

    Inference reads only the first group, so the other 12 are left out of the model and of its parameters.
    """
    model, model_config = build_inference_model(published="medium")
    full_config = RFDETRMediumConfig(pretrain_weights=str(MEDIUM_WEIGHTS))
    full = build_model_from_config(full_config)
    load_pretrain_weights(full, full_config)
    full.eval()
    full.export()
    image = _image(model_config.resolution)

    with torch.no_grad():
        boxes, logits = model(image)
        full_boxes, full_logits = full(image)
        torch._dynamo.reset()
        compiled_boxes, compiled_logits = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)(image)

    assert full_config.group_detr == 13 and model_config.group_detr == 1
    torch.testing.assert_close(boxes, full_boxes)
    torch.testing.assert_close(logits, full_logits)
    assert torch.equal(compiled_boxes, boxes)
    assert torch.equal(compiled_logits, logits)
    assert count_params(model) < count_params(full)


def _init_args(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read the ``init_args`` of the model and of the training configuration of a YAML file as plain data."""
    content = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]
    return content["model_config"]["init_args"], content["train_config"]["init_args"]


def _changed(base: dict[str, Any], derived: dict[str, Any]) -> dict[str, Any]:
    """The keys of ``derived`` whose value differs from ``base``; both hold the same keys."""
    assert set(derived) == set(base)
    return {key: value for key, value in derived.items() if base[key] != value}


def _own_run(path: Path) -> dict[str, Any]:
    """The training keys that only name the run of a file: its output_dir and W&B run."""
    return {"output_dir": f"/leonardo_work/IscrC_EoDT/tcentonz/runs/{path.stem}", "run": path.stem}


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("eodt_vitb", {"backbone_name": "vit_base_patch14_reg4_dinov2"}),
        ("eodt_vitl", {"backbone_name": "vit_large_patch14_reg4_dinov2", "num_l2_blocks": 4}),
    ],
)
def test_eodt_on_larger_vit(name: str, changes: dict[str, Any]) -> None:
    """EoDT on ViT-B (L2 = 3) and ViT-L (L2 = 4) is the ViT-S selection YAML with only the backbone and L2 changed."""
    path = UNTRAINED_YAMLS[name]
    base_model, base_train = _init_args(MODEL_YAMLS["eodt_selection"])
    model, train = _init_args(path)

    assert _changed(base_model, model) == changes
    assert _changed(base_train, train) == _own_run(path)
    load_configs(path)


def _last_block_only(path: Path) -> dict[str, Any]:
    """The model keys of a ring without projector: the decoder reads only the last block of the ViT."""
    return {"out_feature_indexes": [24 if "vitl" in path.name else 12], "projector": False}


@pytest.mark.parametrize(
    ("derived", "base", "changes"),
    [
        # the rings of the Medium, the pattern of the others
        ("baseline/baseline_medium_nowin.yaml", "baseline/baseline_medium_win.yaml", {"num_windows": 1}),
        ("baseline/baseline_medium_nowin_noproj.yaml", "baseline/baseline_medium_nowin.yaml", None),
        ("baseline/baseline_vitb_576_2xldec_nowin.yaml", "baseline/baseline_vitb_576_2xldec.yaml", {"num_windows": 1}),
        ("baseline/baseline_vitb_576_2xldec_nowin_noproj.yaml", "baseline/baseline_vitb_576_2xldec_nowin.yaml", None),
        (
            "baseline/baseline_vitl_576_2xldec_nowin_lrcd1.yaml",
            "baseline/baseline_vitl_576_2xldec_lrcd1.yaml",
            {"num_windows": 1},
        ),
        (
            "baseline/baseline_vitl_576_2xldec_nowin_noproj_lrcd1.yaml",
            "baseline/baseline_vitl_576_2xldec_nowin_lrcd1.yaml",
            None,
        ),
        # the decoder of the Max has one window already: only the ring without projector
        ("baseline/baseline_vitl_576_maxdec_noproj_lrcd1.yaml", "baseline/baseline_vitl_576_maxdec_lrcd1.yaml", None),
        ("eodt/eodt_vitb_576_l2-3_learned.yaml", "eodt/eodt_vitb_576_l2-3_selection.yaml", {"query_mode": "learned"}),
        ("eodt/eodt_vitl_576_l2-4_learned.yaml", "eodt/eodt_vitl_576_l2-4_selection.yaml", {"query_mode": "learned"}),
    ],
    ids=[
        "medium_nowin",
        "medium_nowin_noproj",
        "vitb_2xldec_nowin",
        "vitb_2xldec_nowin_noproj",
        "vitl_2xldec_nowin",
        "vitl_2xldec_nowin_noproj",
        "vitl_maxdec_noproj",
        "eodt_vitb_learned",
        "eodt_vitl_learned",
    ],
)
def test_latency_only_rings(derived: str, base: str, changes: dict[str, Any] | None) -> None:
    """The rings of the baseline and EoDT learned on ViT-B and ViT-L, for the latency only, are built as the rings of
    the Medium: a copy of their model with only the fields of their role changed (``None``: the ring without projector)
    and the training configuration with only their own output_dir and run.
    """
    base_path, path = CONFIGS / base, CONFIGS / derived
    base_model, base_train = _init_args(base_path)
    model, train = _init_args(path)
    content, base_content = (yaml.safe_load(file.read_text(encoding="utf-8")) for file in (path, base_path))

    assert _changed(base_model, model) == (changes if changes is not None else _last_block_only(path))
    assert _changed(base_train, train) == _own_run(path)
    for key in ("model_config", "train_config"):  # same classes
        assert content["model"][key]["class_path"] == base_content["model"][key]["class_path"]
    load_configs(path)


@pytest.mark.parametrize("name", list(LATENCY_ONLY_EODT))
def test_latency_only_eodt_yaml(name: str) -> None:
    """EoDT at 880 px and in the latency map copies its 576 px YAML with only the fields of its factor.

    ``positional_encoding_size``, absent from the 576 px files (default 576 // 16 = 36), is written wherever resolution
    or patch change and equals resolution // patch_size. The training configuration changes only in output_dir and run;
    the constraints of EoDT hold: L2 at most the blocks of the ViT and, with selection, Q at most the patches of the
    grid (learned queries are not patches: no such limit).
    """
    base, changes = LATENCY_ONLY_EODT[name]
    path, base_path = CONFIGS / "eodt" / f"{name}.yaml", CONFIGS / "eodt" / f"{base}.yaml"
    base_model, base_train = _init_args(base_path)
    model, train = _init_args(path)
    content, base_content = (yaml.safe_load(file.read_text(encoding="utf-8")) for file in (path, base_path))

    assert "positional_encoding_size" not in base_model
    if {"resolution", "patch_size"} & set(changes):
        base_model = {**base_model, "positional_encoding_size": 576 // 16}
    assert _changed(base_model, model) == changes
    assert _changed(base_train, train) == _own_run(path)
    for key in ("model_config", "train_config"):  # same classes
        assert content["model"][key]["class_path"] == base_content["model"][key]["class_path"]
    model_config = load_configs(path)[0]
    grid = model_config.resolution // model_config.patch_size
    assert grid * model_config.patch_size == model_config.resolution
    assert model_config.positional_encoding_size == grid
    if model_config.query_mode == "selection":
        assert model_config.num_queries <= grid**2
    assert model_config.num_l2_blocks <= (24 if model_config.backbone_name.startswith("vit_large") else 12)


@pytest.mark.parametrize(("resolution", "patch_size"), [(504, 14), (720, 20), (880, 20)])
def test_eodt_dinov2_resampled(resolution: int, patch_size: int) -> None:
    """At patch 14 and 20 the backbone of EoDT holds the pretrained DINOv2, resampled as timm's checkpoint_filter_fn.

    Patch embedding: FlexiViT resize, unchanged at the native patch 14. Positional embedding of the patches:
    bicubic antialiased interpolation from the native 37 x 37 grid; the position of CLS comes first, as in RF-DETR's
    class (timm keeps only the patches). The blocks are the pretrained ones: the query is the first third of timm's
    ``qkv``. On ViT-S; ViT-B and ViT-L load through the same code (test_inference_model builds them from their YAML).
    """
    native = timm.create_model(VITS, pretrained=True, num_classes=0)
    backbone = EoDTBackbone(VITS, resolution, patch_size, 3, pretrained=True)
    embeddings = backbone.vit.embeddings
    projection = embeddings.patch_embeddings.projection.weight
    grid = resolution // patch_size
    weight = resample_patch_embed(
        native.patch_embed.proj.weight, [patch_size, patch_size], interpolation="bicubic", antialias=True
    )
    pos_embed = resample_abs_pos_embed(
        native.pos_embed, new_size=[grid, grid], num_prefix_tokens=0, interpolation="bicubic", antialias=True
    )

    assert backbone.grid_size == (grid, grid)
    assert projection.shape[-2:] == (patch_size, patch_size)
    assert embeddings.position_embeddings.shape[1] == 1 + grid * grid
    assert torch.equal(projection, weight)
    assert torch.equal(embeddings.position_embeddings[:, 1:], pos_embed)
    assert torch.equal(projection, native.patch_embed.proj.weight) == (patch_size == 14)
    query = backbone.vit.encoder.layer[0].attention.attention.query.weight
    assert torch.equal(query, native.blocks[0].attn.qkv.weight[: backbone.embed_dim])


@pytest.mark.parametrize(
    "name",
    [
        "eodt_vitb_880p20_l2-3_selection",
        "eodt_vitb_720p20_l2-3_selection",
        "eodt_vitb_704_l2-3_selection",
        "eodt_vitb_504p14_l2-3_selection",
    ],
)
def test_latency_only_eodt_input(name: str) -> None:
    """The evaluation pipeline of the benchmark gives the square input of the model, also when not a multiple of 64."""
    model_config = load_configs(CONFIGS / "eodt" / f"{name}.yaml")[0]
    images = val_images(_coco_mini_config(), model_config)
    resolution = model_config.resolution

    assert {tuple(image.shape) for image in images} == {(1, 3, resolution, resolution)}


def test_maxdec_baseline_has_no_windows() -> None:
    """The baseline on ViT-L with the decoder of the Max has one window, as the Max of Table 7: no ring without
    windows to add.
    """
    assert _init_args(UNTRAINED_YAMLS["baseline_vitl_maxdec"])[0]["num_windows"] == 1
    assert _init_args(UNTRAINED_YAMLS["rfdetr_table7_max"])[0]["num_windows"] == 1


@pytest.mark.parametrize("size", list(TABLE_7))
def test_table7_architecture(size: str) -> None:
    """XL, 2XL and Max hold the values of Table 7 and, with 13 groups, the parameters of the paper to the printed digit.

    The training configuration is the one of the baseline, with only its own output_dir and run.
    """
    path = UNTRAINED_YAMLS[f"rfdetr_table7_{size}"]
    resolution, patch, windows, layers, params, _ = TABLE_7[size]
    model_config = load_configs(path)[0]
    with_groups = model_config.model_copy(update={"group_detr": 13})  # how the paper counts them, as for the Medium

    assert (model_config.resolution, model_config.patch_size, model_config.num_windows) == (resolution, patch, windows)
    assert (model_config.dec_layers, model_config.num_queries) == (layers, 300)
    assert model_config.encoder == "dinov2_windowed_base"
    assert model_config.positional_encoding_size == resolution // patch
    assert model_config.group_detr == 1 and model_config.pretrain_weights is None
    assert round(count_params(build_model_from_config(with_groups)) / 1e6, 1) == params
    assert _changed(_init_args(MODEL_YAMLS["baseline_win"])[1], _init_args(path)[1]) == _own_run(path)


def test_paper_numbers_of_the_medium() -> None:
    """The calibration of the comparison: the paper's Medium has 33.7 M parameters with 13 groups and 78.8 GFLOPs.

    The GFLOPs are 2 x the MACs counted here, with one group, about 0.7% fewer than the paper's.
    """
    medium = build_model_from_config(RFDETRMediumConfig(pretrain_weights=None))
    one_group = build_model_from_config(RFDETRMediumConfig(pretrain_weights=None, group_detr=1)).eval()
    one_group.export()
    one_group.requires_grad_(False)

    assert round(count_params(medium) / 1e6, 1) == 33.7
    assert 2 * count_macs(one_group, 576)["total"] / 1e9 == pytest.approx(78.8, rel=0.01)


@pytest.mark.gpu
@pytest.mark.parametrize("size", list(TABLE_7))
def test_table7_gflops(size: str) -> None:
    """XL, 2XL and Max: 2 x the MACs are the GFLOPs of the paper within 1%, as for the Medium."""
    resolution, *_, gflops = TABLE_7[size]
    model, _ = build_inference_model(model_yaml=UNTRAINED_YAMLS[f"rfdetr_table7_{size}"])

    assert 2 * count_macs(model, resolution)["total"] / 1e9 == pytest.approx(gflops, rel=0.01)


def test_published_configs() -> None:
    """Every published model keeps RF-DETR's architecture and weight file, with one group of queries."""
    for name, config_class in PUBLISHED.items():
        config = published_config(name)
        default = config_class()
        assert config.group_detr == 1
        assert Path(str(config.pretrain_weights)).name == config_class.model_fields["pretrain_weights"].default
        for field in ("resolution", "patch_size", "num_windows", "dec_layers", "num_queries", "hidden_dim", "encoder"):
            assert getattr(config, field) == getattr(default, field), (name, field)


class _Attention(nn.Module):
    """One linear layer and one SDPA on the pixels of the image as tokens: 2 heads of dimension 4."""

    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(3, 24)

    def forward(self, image: Tensor) -> Tensor:
        tokens = image.flatten(2).transpose(1, 2)  # [1, N, 3]
        q, k, v = self.qkv(tokens).unflatten(-1, (3, 2, 4)).permute(2, 0, 3, 1, 4)  # each [1, 2, N, 4]
        return F.scaled_dot_product_attention(q, k, v)


def test_count_macs_counts_sdpa_on_cpu() -> None:
    """On the CPU the attention is counted too: QK^T and AV, N * N * d MACs each per head."""
    resolution = 4
    tokens = resolution * resolution
    expected = tokens * 3 * 24 + 2 * (2 * tokens * tokens * 4)  # linear + two heads x (QK^T + AV)

    assert count_macs(_Attention(), resolution)["total"] == expected


@pytest.mark.gpu
def test_count_macs_same_on_cpu_and_gpu() -> None:
    """The math backend of SDPA gives the same count on CPU and GPU."""
    model = _small_eodt("selection")
    model.export()
    model.requires_grad_(False)

    on_cpu = count_macs(model, 224)
    on_gpu = count_macs(model.cuda(), 224)

    assert on_cpu == on_gpu


def test_load_checkpoint_is_strict(tmp_path: Path) -> None:
    """A ``.pth`` of RF-DETR's ``BestModelCallback`` loads all the weights; a missing tensor is an error."""
    model = _small_eodt("selection")
    path = tmp_path / "last_ema.pth"
    torch.save({"model": model.state_dict(), "args": {"epochs": 12}}, path)
    other = _small_eodt("selection", seed=1)

    load_checkpoint(other, path)

    for (name, tensor), (other_name, other_tensor) in zip(model.state_dict().items(), other.state_dict().items()):
        assert name == other_name and torch.equal(tensor, other_tensor), name
    state = model.state_dict()
    del state["query_feat.weight"]
    torch.save({"model": state}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(other, path)


A100_PROTOCOL = {
    "dataset_dir": "/leonardo_scratch/fast/IscrC_EoDT/coco",
    "num_images": None,
    "num_workers": 7,
    "warmup_iters": 500,
    "device": "cuda",
    "amp_dtype": "bf16",
    "inference_mode": False,
    "cudnn_benchmark": False,
    "compile": True,
    "compile_mode": "default",
    "compile_backend": "inductor",
    "fullgraph": True,
    "inductor": {},
    "dynamo": {},
}
# The compiler settings of Niccolò kept by the protocols with CUDA graphs (a100_cudagraphs.yaml says which are left out)
NICCOLO_INDUCTOR = {
    "triton.cudagraphs": True,
    "cpp_wrapper": False,
    "combo_kernels": True,
    "combo_kernel_allow_mixed_sizes": 0,
    "size_asserts": False,
    "alignment_asserts": False,
    "scalar_asserts": False,
}
NEW_PROTOCOLS = ("a100_cudagraphs", "a100_cudagraphs_fp16", "h200", "h200_fp16")


def _protocol(name: str) -> BenchmarkConfig:
    """Read the protocol ``configs/benchmark/<name>.yaml``."""
    return load_benchmark_config(CONFIGS / "benchmark" / f"{name}.yaml")


def _differences(first: BenchmarkConfig, second: BenchmarkConfig) -> set[str]:
    """The keys where two protocols differ."""
    return {key for key, value in first.model_dump().items() if getattr(second, key) != value}


def test_protocol_files(tmp_path: Path) -> None:
    """``a100.yaml`` holds the protocol of §6 as decided for step 13; a wrong file is rejected."""
    a100 = _protocol("a100")
    local = _protocol("local")

    assert a100.model_dump() == A100_PROTOCOL  # the settings of the compiler at PyTorch's defaults
    # the local trial differs only where the PC cannot do the same
    assert _differences(local, a100) == {"dataset_dir", "num_workers", "warmup_iters", "amp_dtype", "compile_backend"}

    content = yaml.safe_load((CONFIGS / "benchmark" / "a100.yaml").read_text(encoding="utf-8"))
    for broken in ({**content, "batch_size": 1}, {key: value for key, value in content.items() if key != "fullgraph"}):
        path = tmp_path / "broken.yaml"
        path.write_text(yaml.safe_dump(broken), encoding="utf-8")
        with pytest.raises(ValueError):
            load_benchmark_config(path)
    path.write_text((CONFIGS / "benchmark" / "a100.yaml").read_text(encoding="utf-8") + "fullgraph: false\n", "utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_benchmark_config(path)


def test_protocol_files_with_cuda_graphs() -> None:
    """The protocols with the compiler settings of Niccolò differ from a100.yaml only in the settings of the compiler.

    The fp16 variants differ from their protocol only in the precision, the H200 of Legion from the A100 only in the
    dataset folder; the local trial with CUDA graphs only where the PC cannot do the same (no triton for Inductor).
    """
    a100, protocol = _protocol("a100"), _protocol("a100_cudagraphs")

    assert protocol.model_dump() == {
        **A100_PROTOCOL,
        "inference_mode": True,
        "cudnn_benchmark": True,
        "inductor": NICCOLO_INDUCTOR,
        "dynamo": {},  # inline_inbuilt_nn_modules does nothing in 2.14, a single input size needs no recompile_limit
    }
    assert _differences(protocol, a100) == {"inference_mode", "cudnn_benchmark", "inductor"}
    assert _differences(_protocol("a100_cudagraphs_fp16"), protocol) == {"amp_dtype"}
    assert _protocol("a100_cudagraphs_fp16").amp_dtype == "fp16"
    assert _differences(_protocol("h200"), protocol) == {"dataset_dir"}
    assert _protocol("h200").dataset_dir == "/home/tcentonze/coco"
    assert _differences(_protocol("h200_fp16"), _protocol("h200")) == {"amp_dtype"}
    assert _protocol("h200_fp16").amp_dtype == "fp16"
    local = _protocol("local_cudagraphs")
    assert _differences(local, protocol) == {
        "dataset_dir",
        "num_workers",
        "warmup_iters",
        "amp_dtype",
        "compile_backend",
        "inductor",
    }
    assert (local.compile_backend, local.inductor, local.amp_dtype) == ("cudagraphs", {}, None)


@pytest.mark.skipif(Version(torch.__version__).release < (2, 14), reason="the new protocols are for PyTorch 2.14")
@pytest.mark.parametrize("name", NEW_PROTOCOLS)
def test_protocol_keys_exist_in_torch(name: str) -> None:
    """Every setting of Inductor and Dynamo of the new protocols exists in the installed PyTorch (2.14)."""
    protocol = _protocol(name)

    with _compiler_settings(protocol):
        assert torch._inductor.config.triton.cudagraphs is True
        assert torch._inductor.config.alignment_asserts is False
        assert torch.backends.cudnn.benchmark is True


def test_compiler_settings_are_applied_and_restored() -> None:
    """cuDNN autotuning and the settings of Inductor and Dynamo hold inside the context and are restored after it;
    a setting that PyTorch does not have is an error.
    """
    config = _coco_mini_config(
        cudnn_benchmark=True, inductor={"size_asserts": False}, dynamo={"suppress_errors": True}, check_data=False
    )
    before = torch.backends.cudnn.benchmark, torch._inductor.config.size_asserts, torch._dynamo.config.suppress_errors

    with _compiler_settings(config):
        inside = (
            torch.backends.cudnn.benchmark,
            torch._inductor.config.size_asserts,
            torch._dynamo.config.suppress_errors,
        )

    assert inside == (True, False, True)
    after = torch.backends.cudnn.benchmark, torch._inductor.config.size_asserts, torch._dynamo.config.suppress_errors
    assert after == before
    with pytest.raises(AttributeError), _compiler_settings(_coco_mini_config(inductor={"no_such_setting": 1})):
        pass
    assert torch.backends.cudnn.benchmark == before[0]


def test_inference_context() -> None:
    """``inference_mode`` or ``no_grad``, and autocast only when a precision is given."""
    weight = torch.ones(2, 2)
    with _inference_context(torch.device("cpu"), "bf16", inference_mode=True):
        assert torch.is_inference_mode_enabled()
        assert (torch.ones(1, 2) @ weight).dtype == torch.bfloat16
    with _inference_context(torch.device("cpu"), None, inference_mode=False):
        assert not torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        assert (torch.ones(1, 2) @ weight).dtype == torch.float32


@pytest.mark.gpu
def test_inference_context_fp16() -> None:
    """With ``"fp16"`` the matrix products run in fp16 under autocast."""
    with _inference_context(torch.device("cuda"), "fp16", inference_mode=True):
        assert (torch.ones(1, 2, device="cuda") @ torch.ones(2, 2, device="cuda")).dtype == torch.float16


def _record(mean_ms: float, **changes: Any) -> dict[str, Any]:
    """Return a minimal benchmark record with the given mean latency."""
    return {
        "model": {"name": "m"},
        "latency_ms": {"mean": mean_ms},
        "fps": 1000 / mean_ms,
        "peak_memory_mib": 100.0,
        "params": 1000,
        "macs": {"total": 50, "vit": 50, "other": 0},
        "compiled": True,
        "amp_dtype": "bf16",
        "protocol": {"amp_dtype": "bf16"},
        **changes,
    }


def test_compare_results() -> None:
    """Same parameters and MACs and mean latencies within 2%."""
    assert MAX_LATENCY_DIFF == 0.02
    assert compare_results(_record(10.0), _record(10.15)) == []
    assert len(compare_results(_record(10.0), _record(10.3))) == 1
    assert len(compare_results(_record(10.3), _record(10.0))) == 1  # symmetric
    assert len(compare_results(_record(10.0), _record(10.0, params=1001))) == 1


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ({"compiled": False}, {}, "not compiled in job 1"),
        ({}, {"compiled": False}, "not compiled in job 2"),
        ({"compiled": False}, {"compiled": False}, "not compiled in both jobs"),
        ({"amp_dtype": None}, {}, "amp_dtype None instead of bf16 in job 1"),
        ({}, {"amp_dtype": None}, "amp_dtype None instead of bf16 in job 2"),
        ({"amp_dtype": None}, {"amp_dtype": None}, "amp_dtype None instead of bf16 in both jobs"),
        ({"cudagraph_skips": 1}, {}, "CUDA graphs skipped in job 1"),
        ({"cudagraph_skips": 2}, {"cudagraph_skips": 1}, "CUDA graphs skipped in both jobs"),
    ],
    ids=[
        "eager_1",
        "eager_2",
        "eager_both",
        "fp32_1",
        "fp32_2",
        "fp32_both",
        "cudagraph_skips_1",
        "cudagraph_skips_both",
    ],
)
def test_compare_results_fails_outside_the_protocol(
    first: dict[str, Any], second: dict[str, Any], expected: str
) -> None:
    """A model not compiled or not in the precision of the protocol fails, even when the two jobs agree."""
    assert compare_results(_record(10.0, **first), _record(10.0, **second)) == [expected]


def test_compare_results_follows_the_precision_of_the_protocol() -> None:
    """fp32 is right when the protocol asks for it (GTX 1650), and so is fp16; two jobs with different protocols still
    differ. A record of the jobs before the CUDA events and the CUDA graphs has no ``cudagraph_skips``: still valid.
    """
    fp32 = {"amp_dtype": None, "protocol": {"amp_dtype": None}}
    fp16 = {"amp_dtype": "fp16", "protocol": {"amp_dtype": "fp16"}}

    assert compare_results(_record(10.0, **fp32), _record(10.0, **fp32)) == []
    assert compare_results(_record(10.0, **fp16), _record(10.0, **fp16)) == []
    assert compare_results(_record(10.0), _record(10.0, **fp32)) == ["amp_dtype differs: bf16 vs None"]
    assert compare_results(_record(10.0), _record(10.0, cudagraph_skips=0)) == []


def test_compare_command(tmp_path: Path) -> None:
    """``benchmark.py compare`` prints a verdict per model and returns 1 when one of them fails."""
    means = {"job1": {"stable": 10.0, "unstable": 10.0}, "job2": {"stable": 10.15, "unstable": 10.3}}
    for job, models in means.items():
        (tmp_path / job).mkdir()
        for name, mean in models.items():
            (tmp_path / job / f"{name}.json").write_text(json.dumps(_record(mean)), encoding="utf-8")
        (tmp_path / job / "eager.json").write_text(json.dumps(_record(10.0, compiled=False)), encoding="utf-8")
        (tmp_path / job / "fp32.json").write_text(json.dumps(_record(10.0, amp_dtype=None)), encoding="utf-8")
        half = _record(10.0, amp_dtype="fp16", protocol={"amp_dtype": "fp16"}, latency_cuda_events_ms={"mean": 9.5})
        (tmp_path / job / "half.json").write_text(json.dumps(half), encoding="utf-8")

    run = subprocess.run(
        [sys.executable, str(BENCHMARK_SCRIPT), "compare", str(tmp_path / "job1"), str(tmp_path / "job2")],
        capture_output=True,
        text=True,
    )

    assert run.returncode == 1, run.stderr
    lines = run.stdout.splitlines()
    names = ("stable", "unstable", "eager", "fp32", "half")
    rows = {line.split()[0]: line for line in lines if line.startswith(names) and ("PASS" in line or "FAIL" in line)}
    assert "compiled" in lines[0] and "amp" in lines[0] and "ev (1)" in lines[0]
    assert rows["half"].endswith("PASS") and "fp16/fp16" in rows["half"] and " 9.500 " in rows["half"]
    assert rows["stable"].endswith("PASS") and "yes/yes" in rows["stable"] and "bf16/bf16" in rows["stable"]
    assert "FAIL: mean latency differs by 3.0%" in rows["unstable"]
    assert "no/no" in rows["eager"] and "FAIL: not compiled in both jobs" in rows["eager"]
    assert "fp32/fp32" in rows["fp32"] and "FAIL: amp_dtype None instead of bf16 in both jobs" in rows["fp32"]
    assert run.stdout.strip().endswith("step 13: FAIL")


def _coco_mini_config(*, check_data: bool = True, **changes: Any) -> BenchmarkConfig:
    """Return a short run on the CPU over coco_mini, with graph capture and fullgraph, and PyTorch's defaults."""
    if check_data and not COCO_MINI.exists():
        pytest.skip(f"{COCO_MINI} not found")
    return BenchmarkConfig(
        **{
            "dataset_dir": str(COCO_MINI),
            "num_images": 3,
            "num_workers": 0,
            "warmup_iters": 2,
            "device": "cpu",
            "amp_dtype": None,
            "inference_mode": False,
            "cudnn_benchmark": False,
            "compile": True,
            "compile_mode": "default",
            "compile_backend": "eager",
            "fullgraph": True,
            "inductor": {},
            "dynamo": {},
            **changes,
        }
    )


@pytest.mark.parametrize(
    "source",
    [
        {"model_yaml": MODEL_YAMLS["eodt_selection"]},
        {"model_yaml": MODEL_YAMLS["baseline_win"]},
        pytest.param({"published": "medium"}, marks=needs_medium),
    ],
    ids=["eodt_selection", "baseline_win", "rfdetr_medium"],
)
def test_run_on_coco_mini(source: dict[str, Any]) -> None:
    """A run writes a complete JSON record: compiled, one time per image, same outputs as the eager model."""
    record = run_benchmark(_coco_mini_config(), **source)

    json.dumps(record)  # serializable
    assert record["compiled"] is True and record["amp_dtype"] is None and record["fallback_errors"] == []
    assert record["num_images"] == 3
    no_difference = {"scores": 0.0, "boxes": 0.0}
    assert record["max_abs_diff_from_eager_fp32"] == no_difference
    assert record["same_top_q"] == {
        "positions_changed": 0,
        "patches_changed": 0,
        "eager_vs_eager_fp32": no_difference,
        "compiled_vs_eager": no_difference,
    }
    assert 0 < record["latency_ms"]["median"] <= record["latency_ms"]["p95"]
    assert record["fps"] == pytest.approx(1000 / record["latency_ms"]["mean"])
    assert record["macs"]["other"] == 0 and record["params"] > 0
    assert record["model"]["attention"] == "sdpa" and record["model"]["resolution"] == 576
    assert record["protocol"]["compile_backend"] == "eager"
    assert record["environment"]["git_commit"] and record["environment"]["node"]
    # outside CUDA: no CUDA events, no GPU memory, no CUDA graphs
    assert record["latency_cuda_events_ms"] is None and record["peak_memory_reserved_mib"] is None
    assert record["cudagraph_skips"] == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    "source",
    [{"model_yaml": MODEL_YAMLS["eodt_selection"]}, {"model_yaml": MODEL_YAMLS["baseline_win"]}],
    ids=["eodt_selection", "baseline_win"],
)
def test_run_with_cuda_graphs(source: dict[str, Any]) -> None:
    """With CUDA graphs on the GPU the graphs are recorded and replayed, never skipped, and give the eager outputs.

    Dynamo's ``cudagraphs`` backend uses the CUDA graph trees of Inductor without triton (missing on Windows): the
    outputs of a replay overwrite the previous ones, and the top-Q imposed on the compiled model must reach the graph.
    ``max_abs_diff_from_eager_fp32`` comes from a replay after the timing, the check with the same top-Q from three
    calls (warm-up, recording, replay).
    """
    config = _coco_mini_config(
        device="cuda",
        num_images=5,
        warmup_iters=5,
        inference_mode=True,
        cudnn_benchmark=True,
        compile_backend="cudagraphs",
    )

    record = run_benchmark(config, **source)

    no_difference = {"scores": 0.0, "boxes": 0.0}
    assert record["compiled"] is True and record["fallback_errors"] == []
    assert record["cudagraph_skips"] == 0
    assert record["inductor_counters"]["cudagraph_recorded_non_static_inputs"] > 0  # a graph was recorded
    assert record["max_abs_diff_from_eager_fp32"] == no_difference
    assert record["same_top_q"]["compiled_vs_eager"] == no_difference
    events, latency = record["latency_cuda_events_ms"], record["latency_ms"]
    assert 0 < events["mean"] <= latency["mean"]  # the events are recorded inside the window of perf_counter
    assert record["peak_memory_reserved_mib"] >= record["peak_memory_mib"] > 0


@pytest.mark.gpu
def test_run_in_fp16() -> None:
    """A run in fp16 is measured in fp16, without fallback, and stays close to the eager fp32 model."""
    record = run_benchmark(
        _coco_mini_config(device="cuda", amp_dtype="fp16"), model_yaml=MODEL_YAMLS["eodt_selection"]
    )

    assert record["amp_dtype"] == "fp16" and record["compiled"] is True and record["fallback_errors"] == []
    assert record["same_top_q"]["compiled_vs_eager"] == {"scores": 0.0, "boxes": 0.0}  # graph capture only
    assert record["same_top_q"]["eager_vs_eager_fp32"]["scores"] < 0.05


class _GraphBreak(nn.Module):
    """A model with a graph break: ``torch.compile`` with ``fullgraph`` fails on it."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        torch._dynamo.graph_break()
        value = image.mean() * self.scale
        return value.expand(1, 2, 4), value.expand(1, 2, 3)


def test_measure_without_compile_when_it_fails() -> None:
    """A model that does not compile is measured in eager mode and the error is recorded (§6)."""
    images = [torch.ones(1, 3, 4, 4)] * 3

    result = measure_latency(_GraphBreak(), images, _coco_mini_config(num_images=None))

    assert result["compiled"] is False
    assert len(result["fallback_errors"]) == 1 and "compile=True" in result["fallback_errors"][0]
    assert result["num_images"] == 3
    assert result["same_top_q"] is None  # no top-Q selection in this model


@pytest.mark.parametrize("name", ["eodt_selection", "baseline_win"])
def test_imposed_top_q(name: str) -> None:
    """The recorded ranking changes nothing; another ranking is not a permutation, and reaches a compiled model.

    Reversing the ranking does not just reverse the outputs: the query in position i gets the i-th ``query_feat``.
    """
    model, model_config = build_inference_model(model_yaml=MODEL_YAMLS[name])
    image = _image(model_config.resolution)

    with torch.no_grad(), _patched_topk() as ranking:
        free_boxes, free_logits = model(image)
    with torch.no_grad(), _patched_topk(ranking[0]):
        same_boxes, same_logits = model(image)
    with torch.no_grad(), _patched_topk(ranking[0].flip(1)):
        other_boxes, other_logits = model(image)
        torch._dynamo.reset()
        compiled_boxes, compiled_logits = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)(image)
    torch._dynamo.reset()

    assert len(ranking) == 1 and ranking[0].shape == (1, model_config.num_queries)
    assert torch.equal(same_boxes, free_boxes) and torch.equal(same_logits, free_logits)
    assert not torch.equal(other_boxes, free_boxes)
    assert not torch.equal(other_logits.flip(1), free_logits)
    assert torch.equal(compiled_boxes, other_boxes) and torch.equal(compiled_logits, other_logits)


def _diagnose_script(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import the diagnosis script; the variable it sets is restored at the end of the test."""
    monkeypatch.setenv("TORCHDYNAMO_VERBOSE", "1")
    spec = importlib.util.spec_from_file_location("diagnose_compile", DIAGNOSE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture_only_protocol(tmp_path: Path) -> Path:
    """Write a protocol on the CPU with graph capture only, the one thing possible without triton."""
    protocol = {
        "dataset_dir": "unused",
        "num_images": None,
        "num_workers": 0,
        "warmup_iters": 1,
        "device": "cpu",
        "amp_dtype": None,
        "inference_mode": False,
        "cudnn_benchmark": False,
        "compile": True,
        "compile_mode": "default",
        "compile_backend": "eager",
        "fullgraph": True,
        "inductor": {},
        "dynamo": {},
    }
    path = tmp_path / "capture_only.yaml"
    path.write_text(yaml.safe_dump(protocol), encoding="utf-8")
    return path


def _run_diagnosis(tmp_path: Path, *cases: str) -> subprocess.CompletedProcess[str]:
    """Run the diagnosis script in its own process, as on Leonardo."""
    return subprocess.run(
        [sys.executable, str(DIAGNOSE_SCRIPT), str(_capture_only_protocol(tmp_path)), *cases],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_diagnosis_runs_only_the_chosen_cases(tmp_path: Path) -> None:
    """``--cases`` runs only the named cases, in bf16 and fp32, each with its time, and builds no model for them."""
    run = _run_diagnosis(tmp_path, "--cases", "reparam_select", "reparam_chain_select")

    assert run.returncode == 0, run.stderr
    assert re.search(r"--- reparam_select \| bf16: ok in \d+\.\d s", run.stdout)
    assert re.search(r"--- reparam_chain_select \| fp32: ok in \d+\.\d s", run.stdout)
    assert "=== first_stage" not in run.stdout and "no index propagation: " not in run.stdout


def test_diagnosis_original_c2f(tmp_path: Path) -> None:
    """RF-DETR's ``C2f.forward`` before the fix (EODT_SPEC.md §8, point 9): Dynamo of PyTorch 2.6 compiles it into
    another function, that of 2.14 into the same one. The fix stays: training and the first protocol use 2.6.
    """
    run = _run_diagnosis(tmp_path, "--cases", "c2f_original")

    assert run.returncode == 0, run.stderr
    diffs = re.findall(r"--- c2f_original \| (?:bf16|fp32): ok in \d+\.\d s max abs diff from eager (\S+)", run.stdout)
    assert len(diffs) == 2
    if Version(torch.__version__).release < (2, 14):
        assert all(float(diff) > 0.1 for diff in diffs)  # the bottlenecks read the same input: wrong outputs
    else:
        assert all(float(diff) == 0 for diff in diffs)


def test_diagnosis_rejects_an_unknown_case(tmp_path: Path) -> None:
    """An unknown case is an error that lists the valid ones."""
    run = _run_diagnosis(tmp_path, "--cases", "nonexistent")

    assert run.returncode == 2
    assert "invalid choice: 'nonexistent'" in run.stderr and "reparam_chain_select" in run.stderr


@pytest.mark.gpu
def test_diagnosis_runs_every_case(tmp_path: Path) -> None:
    """All the cases compile with graph capture: a mistake in the script must not waste a job on Leonardo."""
    run = _run_diagnosis(tmp_path)

    assert run.returncode == 0, run.stderr
    summary = run.stdout[run.stdout.index("\nSummary\n") :]
    assert "FAIL" not in summary
    for name in _CASE_NAMES:
        assert re.search(rf"^{name} +ok \d+\.\d s +ok \d+\.\d s +-", summary, flags=re.M), name


def test_diagnosis_reports_a_failure_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any
) -> None:
    """A failing case prints its traceback, is retried with other settings of Inductor, and does not stop the rest."""
    diagnose = _diagnose_script(monkeypatch)
    config = load_benchmark_config(_capture_only_protocol(tmp_path))

    def broken(run: Any) -> tuple[nn.Module, tuple[Tensor]]:
        return _GraphBreak(), (run.randn(1, 3, 4, 4),)

    results = diagnose.run_cases({"broken": broken, "reparam": diagnose.reparam}, config)
    diagnose.print_summary(results)
    out = capsys.readouterr().out

    assert set(results["broken"]) == {"bf16", "fp32", "bf16, no index propagation", "bf16, no unrolled reductions"}
    assert all(error is not None and seconds > 0 for seconds, error in results["broken"].values())
    assert set(results["reparam"]) == {"bf16", "fp32"} and results["reparam"]["bf16"][1] is None
    assert "Traceback (most recent call last)" in out
    assert "--- broken | bf16: FAIL in" in out and "--- reparam | bf16: ok in" in out
    assert "broken | fp32: Unsupported" in out[out.index("\nErrors\n") :]

