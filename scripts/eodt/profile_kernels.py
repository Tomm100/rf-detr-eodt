# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Profile per kernel of one model of the benchmark with ``torch.profiler`` (audit, D.13b).

It shows which attention kernel SDPA launches (flash, memory-efficient, cuDNN or the math fallback) and where the GPU
time goes. The model is built as ``benchmark.py`` builds it (``build_inference_model``: weights, eval, ``export()``,
no gradients), on the images of val2017 through the evaluation pipeline, in the precision and with the compiler
settings of a YAML file of ``configs/benchmark/``. Three modes, each after its own warm-up:

- ``protocol``: compiled exactly as in the benchmark (with CUDA graphs if the protocol has them): the kernels that the
  latency of the benchmark really runs;
- ``no_cudagraphs``: the same compilation without CUDA graphs, so that every kernel is launched, and seen, on its own;
- ``eager``: not compiled, same precision; every component of the model (``benchmark._components``: L1 and L2 blocks,
  first stage and heads of EoDT; ViT, projector, first stage, decoder and heads of RF-DETR) is a named range, so the
  GPU time per component can be read.

For every mode it writes a summary (GPU time per iteration, per kernel category and per component, the attention
kernels by name, the 30 longest kernels), the table of ``key_averages`` and a trace for Perfetto / chrome://tracing.
The timings under the profiler are only indicative: the latency of the protocol is that of ``benchmark.py``. On a GPU
node, from the code folder (``scripts/leonardo/audit_debug.sh profile`` profiles EoDT-L and the baseline L)::

    python scripts/eodt/profile_kernels.py configs/benchmark/a100_cudagraphs.yaml \
        --model configs/eodt/eodt_vitl_576_l2-4_selection.yaml --output <job>/profile
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

from rfdetr.models.eodt.benchmark import (
    BenchmarkConfig,
    _compile,
    _compiler_settings,
    _components,
    _inference_context,
    build_inference_model,
    environment_info,
    load_benchmark_config,
    val_images,
)

MODES = ("protocol", "no_cudagraphs", "eager")

# kernel categories, by substrings of the lowercase kernel name, checked in this order (the first match wins)
CATEGORIES: list[tuple[str, tuple[str, ...]]] = [
    ("attention", ("flash", "fmha", "attention", "sdpa", "mha_")),
    ("convolution", ("conv", "implicit_gemm", "cudnn")),
    ("gemm", ("gemm", "xmma", "cutlass", "cublas", "nvjet", "matmul", "sm80_", "sm90_", "ampere_", "addmm", "aten::mm")),
    ("grid_sample", ("grid_sampler",)),
    ("topk_sort_gather", ("topk", "sort", "radix", "gather", "scatter")),
    ("triton_fused", ("triton",)),
    ("copy_memset", ("memcpy", "memset", "copy")),
]


def category(kernel: str) -> str:
    """Category of a GPU kernel from its name (``other`` if no rule matches)."""
    name = kernel.lower()
    for label, keys in CATEGORIES:
        if any(key in name for key in keys):
            return label
    return "other"


@contextmanager
def component_ranges(model: nn.Module) -> Iterator[None]:
    """Wrap the forward of every component of :func:`benchmark._components` in a ``record_function`` range.

    The range has the name of the component, so ``key_averages`` adds up the GPU time of all its modules (for instance
    the L1 blocks of EoDT). Used in eager mode only: compilation removes the module boundaries.
    """
    modules = dict(model.named_modules())
    handles = []
    for component, paths in _components(model).items():
        for path in paths:
            module = modules.get(path)
            if module is None:  # e.g. the first stage of learned queries
                continue
            ranges: list[record_function] = []

            def pre_hook(_module: nn.Module, _inputs: Any, name: str = component, stack: list = ranges) -> None:
                stack.append(record_function(f"component::{name}"))
                stack[-1].__enter__()

            def post_hook(_module: nn.Module, _inputs: Any, _output: Any, stack: list = ranges) -> None:
                stack.pop().__exit__(None, None, None)

            handles.append(module.register_forward_pre_hook(pre_hook))
            handles.append(module.register_forward_hook(post_hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def summarize(prof: profile, iterations: int, wall_s: float) -> dict[str, Any]:
    """GPU time per iteration in total, per kernel category, per component and per kernel, in ms.

    With CUPTI (Linux) every GPU kernel is an event of its own, with its name. Without it (the legacy profiler, e.g.
    on Windows) there are no kernel events: the GPU time is then read per aten operator (``self_device_time_total``),
    and ``source`` says so.
    """
    kernels: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for event in prof.events():
        # the ranges of record_function also appear on the GPU timeline: they are not kernels
        annotation = getattr(event, "is_user_annotation", False) or event.name.startswith(("iteration", "component::"))
        if event.device_type == DeviceType.CUDA and not annotation:
            kernels[event.name] += event.time_range.elapsed_us() / 1000
            counts[event.name] += 1
    source = "kernels"
    if not kernels:
        source = "aten operators (no kernel trace)"
        for average in prof.key_averages():
            if average.self_device_time_total > 0 and not average.key.startswith(("component::", "iteration")):
                kernels[average.key] = average.self_device_time_total / 1000
                counts[average.key] = average.count
    per_category: dict[str, float] = defaultdict(float)
    for name, ms in kernels.items():
        per_category[category(name)] += ms
    # GPU time of the kernels launched inside the CPU range of each component: not the span of the range on the GPU
    # timeline, which also counts the GPU idle between those kernels
    components: dict[str, float] = defaultdict(float)
    for event in prof.events():
        if event.device_type == DeviceType.CPU and event.name.startswith("component::"):
            components[event.name.removeprefix("component::")] += event.device_time_total / 1000 / iterations
    total = sum(kernels.values())
    ranked = sorted(kernels.items(), key=lambda item: item[1], reverse=True)
    return {
        "source": source,
        "iterations": iterations,
        "wall_ms_per_iter_under_profiler": wall_s * 1000 / iterations,
        "gpu_ms_per_iter": total / iterations,
        "kernels_per_iter": sum(counts.values()) / iterations,
        "per_category_ms_per_iter": {
            label: ms / iterations for label, ms in sorted(per_category.items(), key=lambda item: -item[1])
        },
        "per_component_ms_per_iter": components or None,
        "attention_kernels": {
            name: {"ms_per_iter": ms / iterations, "calls_per_iter": counts[name] / iterations}
            for name, ms in ranked
            if category(name) == "attention"
        },
        "top_kernels": [
            {
                "name": name,
                "category": category(name),
                "ms_per_iter": ms / iterations,
                "calls_per_iter": counts[name] / iterations,
                "share": ms / total if total else None,
            }
            for name, ms in ranked[:30]
        ],
    }


def profile_mode(
    model: nn.Module, images: list[Tensor], config: BenchmarkConfig, mode: str, warmup: int, out: Path
) -> dict[str, Any]:
    """Warm up and profile one mode on the images; write table and trace; return the summary."""
    device = torch.device(config.device)
    settings = config
    if mode == "no_cudagraphs":
        settings = config.model_copy(update={"inductor": {**config.inductor, "triton.cudagraphs": False}})
    compiled = mode != "eager" and config.compile
    with _compiler_settings(settings):
        torch._dynamo.reset()
        run: Callable[[Tensor], Any] = _compile(model, settings) if compiled else model
        with _inference_context(device, config.amp_dtype, config.inference_mode):
            for image in itertools.islice(itertools.cycle(images), warmup):
                run(image)
            torch.cuda.synchronize(device)
            ranges = component_ranges(model) if mode == "eager" else nullcontext()
            with ranges, profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=mode == "eager"
            ) as prof:
                start = time.perf_counter()
                for image in images:
                    with record_function("iteration"):
                        run(image)
                torch.cuda.synchronize(device)
                wall_s = time.perf_counter() - start
    out.parent.mkdir(parents=True, exist_ok=True)
    table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=60, max_name_column_width=90)
    out.with_name(out.name + "_table.txt").write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(out.with_name(out.name + "_trace.json")))
    return {"mode": mode, "compiled": compiled, **summarize(prof, len(images), wall_s)}


def main() -> None:
    """Profile one model in the modes asked and write one JSON summary per mode."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("protocol", type=Path, help="YAML file of configs/benchmark/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="experiment YAML of configs/eodt or configs/baseline")
    source.add_argument("--published", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--output", type=Path, required=True, help="folder of the results")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--iters", type=int, default=20, help="profiled forward passes, one image each")
    parser.add_argument("--warmup", type=int, default=50, help="forward passes before each profile")
    args = parser.parse_args()

    config = load_benchmark_config(args.protocol)
    if torch.device(config.device).type != "cuda":
        raise SystemExit("the kernel profile needs a CUDA device")
    model, model_config = build_inference_model(model_yaml=args.model, published=args.published)
    model.to(config.device)
    name = args.model.stem if args.model else f"rfdetr_{args.published}"
    images = [image.to(config.device) for image in itertools.islice(val_images(config, model_config), args.iters)]
    sdpa = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }
    for mode in args.modes:
        summary = profile_mode(model, images, config, mode, args.warmup, args.output / f"{name}_{mode}")
        record = {
            "model": name,
            "resolution": model_config.resolution,
            "sdpa_backends_enabled": sdpa,
            "protocol": config.model_dump(),
            **summary,
            "environment": environment_info(config.device),
        }
        path = args.output / f"{name}_{mode}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        attention = ", ".join(f"{k} ({v['ms_per_iter']:.3f} ms)" for k, v in summary["attention_kernels"].items())
        print(f"{name} [{mode}]: GPU {summary['gpu_ms_per_iter']:.3f} ms/iter, "
              f"{summary['kernels_per_iter']:.0f} kernels/iter (from {summary['source']}) -> {path}")
        print(f"  per category: {json.dumps({k: round(v, 3) for k, v in summary['per_category_ms_per_iter'].items()})}")
        if summary["per_component_ms_per_iter"]:
            components = {k: round(v, 3) for k, v in summary["per_component_ms_per_iter"].items()}
            print(f"  per component: {json.dumps(components)}")
        print(f"  attention kernels: {attention or 'none found'}")


if __name__ == "__main__":
    main()
