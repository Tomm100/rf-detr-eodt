# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Where the latency of the benchmark goes beyond the GPU time of the kernels (audit, second round, point 5).

The latency of ``benchmark.measure_latency`` is ``perf_counter`` between two GPU synchronizations around one call of
the compiled model. With CUDA graphs through Inductor, besides the kernels, the window holds: Dynamo's guards, the
wrappers of AOTAutograd and of the compiled graph, the bookkeeping of Inductor's CUDA graph trees (check of the static
inputs, copy of the image into the static input buffer, ``graph.replay()``, reconstruction of the outputs), the gaps
between the kernels of the graph on the GPU and the return from the final synchronization. The model is built and
compiled as ``benchmark.py`` does (``build_inference_model``, the precision and compiler settings of a YAML file of
``configs/benchmark/``, the warm-up of the protocol), on the first images of val2017 already on the GPU. Four timed
loops, each forward alone between two synchronizations as in the protocol:

- ``protocol``: the compiled model of the benchmark;
- ``graph_replay``: the same compilation without Inductor's CUDA graphs, captured by hand once in a
  ``torch.cuda.CUDAGraph``; each forward copies the image into the static input and replays the graph. The same GPU
  work, without Dynamo, AOTAutograd and the CUDA graph trees on the CPU;
- ``graph_replay_no_copy``: the replay alone;
- ``sync_only``: an empty window, the cost of the clock, of the CUDA events and of the synchronization.

Each loop records the latency, the CPU time until the call returns and the time between two CUDA events recorded
around the call. Then ``protocol`` runs again under ``torch.profiler``, still one synchronized forward per window, and
the trace gives the phases of each window: CPU before the first GPU operation, before ``cudaGraphLaunch`` and inside
it, GPU span, busy time and gaps between kernels, and the time after the last kernel. Under the profiler the CPU is
slower: the phases say where the time goes, the timed loops say how much. Nothing of the models is changed. On a GPU
node, from the code folder (``scripts/leonardo/audit_debug.sh overhead`` measures the models of the audit)::

    python scripts/eodt/latency_overhead.py configs/benchmark/a100_cudagraphs.yaml \
        --model configs/eodt/eodt_vitl_576_l2-4_selection.yaml --output <job>/overhead/eodt_vitl.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch._dynamo.utils import counters
from torch.profiler import ProfilerActivity, profile, record_function

from rfdetr.models.eodt.benchmark import (
    BenchmarkConfig,
    _compile,
    _compiler_settings,
    _inference_context,
    _latency_stats,
    build_inference_model,
    environment_info,
    load_benchmark_config,
    val_images,
)

GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
CPU_CATEGORIES = ("cpu_op", "user_annotation", "cuda_runtime", "cuda_driver")
WINDOW = "latency_window"


def timed(call: Callable[[Tensor], Any], images: list[Tensor], device: torch.device) -> dict[str, Any]:
    """Time every call alone, as ``measure_latency``: ``perf_counter`` between two synchronizations, CUDA events inside.

    Returns:
        Statistics in ms of the latency, of the CPU time until the call returns and of the CUDA events.
    """
    latency, returned, events = [], [], []
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for image in images:
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        start_event.record()
        call(image)
        call_end = time.perf_counter()
        end_event.record()
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        latency.append((end - start) * 1000)
        returned.append((call_end - start) * 1000)
        events.append(start_event.elapsed_time(end_event))
    return {
        "latency_ms": _latency_stats(latency),
        "cpu_until_return_ms": _latency_stats(returned),
        "cuda_events_ms": _latency_stats(events),
    }


def capture_graph(run: Callable[[Tensor], Any], image: Tensor) -> tuple[torch.cuda.CUDAGraph, Tensor]:
    """Capture one forward of ``run`` in a CUDA graph, after a warm-up on a side stream (PyTorch's recipe).

    Returns:
        The graph and its static input, where each forward copies its image.
    """
    static_input = image.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(static_input)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(static_input)
    torch.cuda.synchronize()
    return graph, static_input


def _merged(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of time intervals, as disjoint intervals in order."""
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def window_phases(trace_path: Path) -> dict[str, Any]:
    """Phases of every latency window of a chrome trace of :func:`profile_windows`, in ms.

    The CPU timestamps (operators, CUDA runtime calls) and the GPU ones (kernels, copies) share the clock of the trace.
    """
    events = [event for event in json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"] if event.get("ph") == "X"]
    windows = sorted((e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "user_annotation" and e["name"] == WINDOW)
    gpu = sorted((e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") in GPU_CATEGORIES)
    launches = sorted(
        (e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "cuda_runtime" and e["name"].startswith("cudaGraphLaunch")
    )
    cpu = [e for e in events if e.get("cat") in CPU_CATEGORIES and e["name"] != WINDOW]

    phases: dict[str, list[float]] = defaultdict(list)
    cpu_time: dict[str, float] = defaultdict(float)
    cpu_calls: dict[str, int] = defaultdict(int)
    largest_gaps: list[float] = []
    for start, end in windows:
        phases["window"].append((end - start) / 1000)
        for event in cpu:
            if start <= event["ts"] < end:
                cpu_time[event["name"]] += event["dur"] / 1000
                cpu_calls[event["name"]] += 1
        ops = [op for op in gpu if start <= op[0] < end]
        if not ops:  # no kernel events: the profiler has no CUPTI (e.g. on Windows)
            continue
        busy = _merged(ops)
        gaps = [(next_start - previous_end) / 1000 for (_, previous_end), (next_start, _) in zip(busy, busy[1:])]
        largest_gaps.extend(gaps)
        first, last = busy[0][0], busy[-1][1]
        phases["before_first_gpu_op"].append((first - start) / 1000)
        phases["gpu_span"].append((last - first) / 1000)
        phases["gpu_busy"].append(sum(op_end - op_start for op_start, op_end in busy) / 1000)
        phases["gpu_gaps"].append(sum(gaps))
        phases["gpu_ops"].append(len(ops))
        phases["after_last_gpu_op"].append((end - last) / 1000)
        launch = next(((s, e) for s, e in launches if start <= s < end), None)
        if launch is not None:
            graph_first = next((op_start for op_start, _ in ops if op_start >= launch[0]), None)
            phases["cpu_before_graph_launch"].append((launch[0] - start) / 1000)
            phases["graph_launch_call"].append((launch[1] - launch[0]) / 1000)
            if graph_first is not None:
                phases["graph_launch_to_first_kernel"].append((graph_first - launch[0]) / 1000)
                phases["gpu_ops_before_graph"].append(sum(1 for op_start, _ in ops if op_start < launch[0]))
    count = len(windows)
    ranked = sorted(cpu_time.items(), key=lambda item: -item[1])[:40]
    return {
        "windows": count,
        "windows_with_gpu_events": len(phases["gpu_span"]),
        "phases_ms": {name: _latency_stats(values) for name, values in phases.items() if len(values) > 1},
        "largest_gpu_gaps_ms": sorted(largest_gaps, reverse=True)[:20],
        "gpu_gaps_over_5us_per_window": sum(gap > 0.005 for gap in largest_gaps) / max(len(phases["gpu_span"]), 1),
        # nested operators are counted in their parent too: read the rows one by one, do not add them up
        "cpu_events_per_window": {
            name: {"ms": ms / count, "calls": cpu_calls[name] / count} for name, ms in ranked
        },
    }


def profile_windows(run: Callable[[Tensor], Any], images: list[Tensor], device: torch.device, trace: Path) -> None:
    """Profile one synchronized forward per window, as in the timed loop, and write the chrome trace."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for image in images:
            torch.cuda.synchronize(device)
            with record_function(WINDOW):
                run(image)
                torch.cuda.synchronize(device)
    prof.export_chrome_trace(str(trace))


def measure(model: nn.Module, images: list[Tensor], config: BenchmarkConfig, profiled: int, trace: Path) -> dict[str, Any]:
    """All the loops of the module docstring on one model, in the precision and with the compiler of the protocol."""
    device = torch.device(config.device)
    record: dict[str, Any] = {}
    with _compiler_settings(config), _inference_context(device, config.amp_dtype, config.inference_mode):
        torch._dynamo.reset()
        counters.clear()
        run = _compile(model, config) if config.compile else model
        for image in itertools.islice(itertools.cycle(images), config.warmup_iters + 1):  # + 1: the compiling call
            run(image)
        torch.cuda.synchronize(device)
        record["protocol"] = timed(run, images, device)
        record["sync_only"] = timed(lambda image: None, images, device)
        profile_windows(run, images[:profiled], device, trace)
        record["inductor_counters"] = dict(counters["inductor"])
    record["protocol_phases"] = window_phases(trace)

    # the same compilation without Inductor's CUDA graphs, captured by hand
    settings = config.model_copy(update={"inductor": {**config.inductor, "triton.cudagraphs": False}})
    with _compiler_settings(settings), _inference_context(device, config.amp_dtype, config.inference_mode):
        torch._dynamo.reset()
        try:
            graph, static_input = capture_graph(_compile(model, settings) if config.compile else model, images[0])
        except Exception as error:  # noqa: BLE001 - the protocol is already measured
            record["graph_replay"] = record["graph_replay_no_copy"] = {"error": repr(error)}
        else:
            for _ in range(config.warmup_iters):
                graph.replay()

            def replay(image: Tensor) -> None:
                static_input.copy_(image)
                graph.replay()

            record["graph_replay"] = timed(replay, images, device)
            record["graph_replay_no_copy"] = timed(lambda image: graph.replay(), images, device)
    return record


def main() -> None:
    """Measure one model and write its record as JSON (and the trace of the profiled windows next to it)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("protocol", type=Path, help="YAML file of configs/benchmark/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="experiment YAML of configs/eodt or configs/baseline")
    source.add_argument("--published", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--output", type=Path, required=True, help="JSON record; the trace goes next to it")
    parser.add_argument("--images", type=int, default=500, help="images of val2017 of every timed loop")
    parser.add_argument("--profiled", type=int, default=50, help="windows under the profiler")
    args = parser.parse_args()

    config = load_benchmark_config(args.protocol)
    if torch.device(config.device).type != "cuda":
        raise SystemExit("the latency overhead needs a CUDA device")
    model, model_config = build_inference_model(model_yaml=args.model, published=args.published)
    model.to(config.device)
    images = [image.to(config.device) for image in itertools.islice(val_images(config, model_config), args.images)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace = args.output.with_name(args.output.stem + "_trace.json")
    record = {
        "model": str(args.model) if args.model else f"rfdetr_{args.published}",
        "resolution": model_config.resolution,
        "parameter_tensors": len(list(model.parameters())),
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "protocol": config.model_dump(),
        **measure(model, images, config, args.profiled, trace),
        "environment": environment_info(config.device),
    }
    args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")

    def mean(loop: str, key: str) -> str:
        value = record[loop].get(key) if isinstance(record[loop], dict) else None
        return f"{value['mean']:.3f}" if value else "n/a"

    print(f"{record['model']} ({record['parameter_tensors']} parameter tensors) -> {args.output}")
    for loop in ("protocol", "graph_replay", "graph_replay_no_copy", "sync_only"):
        if "error" in record[loop]:
            print(f"  {loop:22s} error: {record[loop]['error']}")
            continue
        print(f"  {loop:22s} latency {mean(loop, 'latency_ms')} ms, CPU until return {mean(loop, 'cpu_until_return_ms')} ms, "
              f"CUDA events {mean(loop, 'cuda_events_ms')} ms")
    phases = record["protocol_phases"]["phases_ms"]
    print("  phases under the profiler (mean ms): " + ", ".join(f"{k} {v['mean']:.3f}" for k, v in phases.items()))


if __name__ == "__main__":
    main()
