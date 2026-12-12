# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the files that run the latency benchmark on Legion (H200, EODT_SPEC.md §6) and for its environment.

The jobs run only on Legion; on the PC these tests check that:
- ``benchmark.sh`` asks for one H200 of the shared node with its share of cores and memory (no --exclusive, no
  --account), with a time limit of 4 hours, prints GPU, CUDA libraries and gcc, and measures the same models of
  ``scripts/leonardo/benchmark.sh`` with ``h200.yaml`` and, right after each, with ``h200_fp16.yaml``; given YAML files
  as arguments, it measures only those, in the same two precisions; the command of the latency map in its header lists
  every YAML file of the map;
- ``env.sh`` loads gcc from the module of the cluster and activates the conda environment in the home without the
  initialization of the shell, with the caches of the offline jobs;
- ``prepare_offline.sh`` puts in the cache the same DINOv2 weights as Leonardo's (its Python code runs here for ViT-S,
  with internet and then offline) and RF-DETR's published checkpoints, and checks COCO val2017;
- the shell scripts have Unix line endings;
- ``requirements-benchmark.txt`` pins the same versions as ``requirements-eodt.txt`` except PyTorch and what comes
  with it.
"""

import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

from rfdetr.models.eodt import load_configs

from tests.eodt.test_benchmark import LATENCY_ONLY_EODT
from tests.eodt.test_leonardo_files import benchmark_lists, list_branch, measure_function, measures

ROOT = Path(__file__).resolve().parents[2]
LEGION = ROOT / "scripts" / "legion"

# The packages of requirements-benchmark.txt that differ from requirements-eodt.txt: PyTorch, torchvision and what
# PyTorch 2.14.1 + cu126 brings (CUDA 12.6 libraries, triton, sympy)
BENCHMARK_ONLY = re.compile(r"^(torch|torchvision|triton|sympy|nvidia-.*|cuda-.*)$")


def _read(name: str) -> str:
    """Read a script of ``scripts/legion``."""
    return (LEGION / name).read_text(encoding="utf-8")


def test_benchmark_job_resources() -> None:
    """One H200 of the shared node with 16 logical CPUs (8 physical cores), 64 GB and a limit of 4 hours."""
    script = _read("benchmark.sh")

    assert "#SBATCH --partition=gpu_h200\n" in script
    for option in ("--nodes=1", "--ntasks=1", "--gres=gpu:1", "--cpus-per-task=16", "--mem=64G"):
        assert f"#SBATCH {option}\n" in script, option
    assert "#SBATCH --time=04:00:00\n" in script  # enough for the latency map, 106 runs of ~1.5 minutes
    assert "#SBATCH --exclusive" not in script and "#SBATCH --account" not in script
    assert "#SBATCH --output=/home/tcentonze/runs/slurm/%x-%j.out\n" in script
    assert 'RUN=(srun --cpus-per-task="$SLURM_CPUS_PER_TASK" python scripts/eodt/benchmark.py run)' in script


def test_benchmark_job_models() -> None:
    """The models of Leonardo's full job, each with h200.yaml then h200_fp16.yaml, after GPU, CUDA and gcc."""
    script = _read("benchmark.sh")
    leonardo = (ROOT / "scripts" / "leonardo" / "benchmark.sh").read_text(encoding="utf-8")
    lists = benchmark_lists(script)

    assert lists == benchmark_lists(leonardo)
    assert measure_function(script) == [
        '"${RUN[@]}" $PROTOCOL "$@" --output "$OUT/$name.json"',
        '"${RUN[@]}" $PROTOCOL_FP16 "$@" --output "$OUT/${name}_fp16.json"',
    ]
    assert measures(script) == ['"$(basename "$yaml" .yaml)" --model "$yaml"', '"rfdetr_$size" --published "$size"']
    assert "FP16_MODELS" not in script
    assert "PROTOCOL=configs/benchmark/h200.yaml\n" in script
    assert "PROTOCOL_FP16=configs/benchmark/h200_fp16.yaml\n" in script
    for path in ("configs/benchmark/h200.yaml", "configs/benchmark/h200_fp16.yaml"):
        assert (ROOT / path).exists()
    for path in lists["MODELS"] + lists["UNTRAINED"]:
        load_configs(ROOT / path)
    start = script.index("srun")
    for command in ("nvidia-smi", "python scripts/eodt/cuda_env.py", "which gcc", "gcc --version"):
        assert script.index(command) < start, command


def test_benchmark_job_with_a_list() -> None:
    """Given YAML files, benchmark.sh checks that they exist before using the GPU and measures only those.

    Each with h200.yaml and then h200_fp16.yaml, through the same ``measure`` as the full job; no published checkpoints.
    """
    script = _read("benchmark.sh")
    body = list_branch(script)

    assert script.index('[ -f "$yaml" ] || {') < script.index("nvidia-smi") < script.index("if [ $# -gt 0 ]")
    assert script.index("measure() {") < script.index("if [ $# -gt 0 ]") < script.index("for yaml in $MODELS $UNTRAINED")
    assert [line.strip() for line in body.splitlines()] == [
        'for yaml in "$@"; do',
        'measure "$(basename "$yaml" .yaml)" --model "$yaml"',
        "done",
        'echo "records in $OUT"',
        "exit 0",
    ]


def _expand_braces(pattern: str) -> list[str]:
    """The words that bash makes of a pattern with braces that are not nested, such as ``a_{1,2}_{b,c}``."""
    parts = [part.split(",") for part in re.split(r"[{}]", pattern)]  # outside the braces there is no comma
    return ["".join(choice) for choice in itertools.product(*parts)]


def test_latency_map_command() -> None:
    """The command in the header measures the latency map: 53 models, each once.

    The 48 YAML files of the map (one factor at a time on ViT-B and ViT-L, selection and learned), the 576 px models
    that they are compared with, and the 2XL of Table 7.
    """
    commands = re.findall(
        r"^#   sbatch scripts/legion/benchmark.sh (\S(?:.*\\\n#)*.*)$", _read("benchmark.sh"), flags=re.M
    )
    assert len(commands) == 1
    paths = [path for word in re.sub(r"\\\n#", "", commands[0]).split() for path in _expand_braces(word)]
    references = {base for base, _ in LATENCY_ONLY_EODT.values()}

    assert len(LATENCY_ONLY_EODT) == 48 and len(references) == 4
    assert len(paths) == len(set(paths)) == 53
    assert set(paths) == {"configs/baseline/rfdetr_table7_2xl.yaml"} | {
        f"configs/eodt/{name}.yaml" for name in {*LATENCY_ONLY_EODT, *references}
    }
    for path in paths:
        load_configs(ROOT / path)


def test_env() -> None:
    """gcc of the cluster, the conda environment in the home, the offline caches in the home."""
    env = _read("env.sh")

    assert "module load gcc/12.4.0\n" in env
    assert "source /share/apps/miniconda3/etc/profile.d/conda.sh\n" in env
    assert 'conda activate "$HOME/envs/eodt-bench"\n' in env
    for line in ("HF_HOME=$WORK_DIR/hf_cache", "HF_HUB_OFFLINE=1", "RF_HOME=$WORK_DIR/rfdetr_cache"):
        assert f"export {line}" in env
    assert "WORK_DIR=$HOME\n" in env
    for name in ("benchmark.sh", "prepare_offline.sh"):
        assert 'source "$HOME/rf-detr-eodt/scripts/legion/env.sh"\n' in _read(name), name


def test_prepare_offline() -> None:
    """Same DINOv2 weights as on Leonardo, downloaded and then loaded offline; published checkpoints; COCO val2017.

    The Python code of the DINOv2 weights runs here for ViT-S only, as for Leonardo's script.
    """
    script = _read("prepare_offline.sh")
    leonardo = (ROOT / "scripts" / "leonardo" / "prepare_offline.sh").read_text(encoding="utf-8")
    pattern = r"SIZES=\"(?P<sizes>[^\"]*)\"\nfor offline in 0 1; do.*?\n    HF_HUB_OFFLINE=\$offline python - \$SIZES <<'EOF'\n(?P<code>.*?)\nEOF\ndone\n"  # noqa: E501
    loop = re.search(pattern, script, flags=re.DOTALL)
    leonardo_loop = re.search(pattern, leonardo, flags=re.DOTALL)

    assert loop is not None and leonardo_loop is not None
    assert loop["sizes"] == leonardo_loop["sizes"]
    # the same loads, comments aside
    loads = [line.split("#")[0].rstrip() for line in loop["code"].splitlines()]
    assert loads == [line.split("#")[0].rstrip() for line in leonardo_loop["code"].splitlines()]
    assert "for name in PUBLISHED:" in script and ".md5_hash" in script
    assert 'root = Path.home() / "coco"' in script and "instances_val2017.json" in script
    for offline, state in (("0", "downloaded"), ("1", "loaded offline")):
        run = subprocess.run(
            [sys.executable, "-", "small"],
            input=loop["code"],
            env={**os.environ, "HF_HUB_OFFLINE": offline},
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        assert f"vit_small_patch14_reg4_dinov2: {state}" in run.stdout.splitlines()


def test_scripts_have_unix_line_endings() -> None:
    """The scripts for Legion keep Unix line endings even when written on Windows."""
    scripts = sorted(LEGION.glob("*.sh"))

    assert {script.name for script in scripts} == {"benchmark.sh", "env.sh", "prepare_offline.sh"}
    for script in scripts:
        assert b"\r\n" not in script.read_bytes(), script.name


def _pins(path: Path) -> dict[str, str]:
    """The pinned packages of a lock file, as ``name: version ; marker``."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith((" ", "#")):
            name, rest = line.split("==", 1)
            pins[f"{name} {rest.split(';', 1)[1].strip() if ';' in rest else ''}".strip()] = rest.split(";")[0].strip()
    return pins


def test_benchmark_requirements() -> None:
    """The environment of the benchmark has the versions of the training one but PyTorch 2.14.1 + cu126 and its deps."""
    eodt, benchmark = _pins(ROOT / "requirements-eodt.txt"), _pins(ROOT / "requirements-benchmark.txt")

    assert benchmark["torch"] == "2.14.1+cu126" and benchmark["torchvision"] == "0.29.1+cu126"
    changed = {key.split()[0] for key in eodt.keys() ^ benchmark.keys()}
    changed |= {key.split()[0] for key in eodt.keys() & benchmark.keys() if eodt[key] != benchmark[key]}
    assert changed and all(BENCHMARK_ONLY.match(name) for name in changed), sorted(changed)
    in_file = (ROOT / "requirements-benchmark.in").read_text(encoding="utf-8")
    assert "torch==2.14.1+cu126\n" in in_file and "--extra-index-url https://download.pytorch.org/whl/cu126" in in_file
