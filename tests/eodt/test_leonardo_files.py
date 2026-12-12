# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Tests for the files that run EoDT and the baseline on Leonardo (steps 6c and 8b of EODT_SPEC.md §9).

The jobs run only on Leonardo; on the PC these tests check that:
- the YAML files of the test jobs and of the overfits on Leonardo, which verify the infrastructure of step 6 on the
  two models of step 10 (EoDT selection and baseline_medium_win) and measure the upper bound of step 11 (3) and the
  models on ViT-L before their run, differ from the YAML they copy only in the keys of their role, so that the recipe
  they test is the real one;
- every W&B run, of EoDT and of the baseline, is named after its YAML file, the WANDB_RUN_ID that
  ``scripts/leonardo/train.sh`` sets;
- ``train.sh`` and ``overfit.sh`` take the YAML file as argument, the files named in their usage comments exist, and
  srun gives each process the cores of sbatch;
- ``prepare_offline.sh`` puts in the cache the DINOv2 weights of the three sizes for EoDT and the baseline (Hugging
  Face; timm's only for ``vit_latency.py``), and its Python code downloads them and then loads them without internet;
- ``benchmark.sh`` (step 13) measures the 24 models of the latency benchmark (EoDT, the rings of the baseline, RF-DETR's
  published checkpoints and the models without trained weights) on a reserved node, with the first protocol or, given
  PROTOCOL and the venv of the benchmark, with the compiler settings of Niccolò and every model in fp16 too; given
  YAML files as arguments, it measures only those, and the command of the latency map in its header lists every YAML
  file of the map;
  ``prepare_offline.sh`` downloads the published checkpoints; ``env.sh`` keeps the modules and the venv of training by
  default; ``benchmark_debug.sh`` tries the new protocol in the debug queue or, given YAML files as arguments,
  measures only those;
- ``eval_published.sh`` evaluates the models of the YAML file of ``configs/eval/`` given as argument, in the debug
  queue, on one GPU and within 30 minutes, from the published checkpoints that ``prepare_offline.sh`` downloads or
  from the ``last_ema.pth`` of our runs;
- the shell scripts have Unix line endings.
"""

import itertools
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from rfdetr.models.eodt import load_configs
from rfdetr.models.eodt.benchmark import PUBLISHED
from tests.eodt.test_benchmark import LATENCY_ONLY_EODT

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
RUNS = "/leonardo_work/IscrC_EoDT/tcentonz/runs"


def _read(name: str) -> dict[str, Any]:
    """Read a YAML file of ``configs`` (``eodt/...`` or ``baseline/...``) as plain data."""
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def _test_job(run: str) -> dict[str, Any]:
    """Keys of a test job: 2 epochs, its own output_dir and W&B run, named after the file."""
    return {"output_dir": f"{RUNS}/{run}", "epochs": 2, "run": run}


def _overfit_on_leonardo(run: str) -> dict[str, Any]:
    """Keys of an overfit on Leonardo: coco_mini on $WORK, bf16, W&B, its own output_dir and W&B run."""
    return {
        "dataset_dir": "/leonardo_work/IscrC_EoDT/tcentonz/data/coco_mini",
        "output_dir": f"{RUNS}/{run}",
        "amp_dtype": "bf16",
        "wandb": True,
        "run": run,
    }


@pytest.mark.parametrize(
    ("base", "derived", "role"),
    [
        ("eodt/eodt_vits_576_l2-3_learned.yaml", "eodt/eodt_vits_576_l2-3_learned_testjob.yaml", _test_job),
        (
            "eodt/eodt_vits_576_l2-3_learned_overfit.yaml",
            "eodt/eodt_vits_576_l2-3_learned_overfit_leonardo.yaml",
            _overfit_on_leonardo,
        ),
        ("eodt/eodt_vits_576_l2-3_selection.yaml", "eodt/eodt_vits_576_l2-3_selection_testjob.yaml", _test_job),
        (
            "eodt/eodt_vits_576_l2-3_selection_overfit.yaml",
            "eodt/eodt_vits_576_l2-3_selection_overfit_leonardo.yaml",
            _overfit_on_leonardo,
        ),
        ("baseline/baseline_medium_win.yaml", "baseline/baseline_medium_win_testjob.yaml", _test_job),
        (
            "baseline/baseline_medium_win_overfit.yaml",
            "baseline/baseline_medium_win_overfit_leonardo.yaml",
            _overfit_on_leonardo,
        ),
        (
            "baseline/rfdetr_table7_2xl_upperbound.yaml",
            "baseline/rfdetr_table7_2xl_upperbound_testjob.yaml",
            _test_job,
        ),
        (
            "baseline/rfdetr_table7_max_upperbound.yaml",
            "baseline/rfdetr_table7_max_upperbound_testjob.yaml",
            _test_job,
        ),
        (
            "eodt/eodt_vitl_576_l2-4_selection_lrcd1.yaml",
            "eodt/eodt_vitl_576_l2-4_selection_lrcd1_testjob.yaml",
            _test_job,
        ),
        (
            "baseline/baseline_vitl_576_maxdec_lrcd1.yaml",
            "baseline/baseline_vitl_576_maxdec_lrcd1_testjob.yaml",
            _test_job,
        ),
        (
            "baseline/baseline_vitl_576_2xldec_lrcd1.yaml",
            "baseline/baseline_vitl_576_2xldec_lrcd1_testjob.yaml",
            _test_job,
        ),
        ("baseline/rfdetr_medium_gd13.yaml", "baseline/rfdetr_medium_gd13_testjob.yaml", _test_job),
        (
            "eodt/eodt_vitl_576_l2-4_learned_lrcd1.yaml",
            "eodt/eodt_vitl_576_l2-4_learned_lrcd1_testjob.yaml",
            _test_job,
        ),
    ],
    ids=[
        "learned_testjob",
        "learned_overfit_leonardo",
        "selection_testjob",
        "selection_overfit_leonardo",
        "baseline_medium_win_testjob",
        "baseline_medium_win_overfit_leonardo",
        "upperbound_2xl_testjob",
        "upperbound_max_testjob",
        "eodt_vitl_testjob",
        "baseline_vitl_maxdec_testjob",
        "baseline_vitl_2xldec_testjob",
        "medium_gd13_testjob",
        "eodt_vitl_learned_testjob",
    ],
)
def test_derived_yaml_changes_only_listed_keys(
    base: str, derived: str, role: Callable[[str], dict[str, Any]]
) -> None:
    """Model and recipe are those of the copied YAML: only the keys of the test job or of Leonardo change."""
    base_content, derived_content = _read(base), _read(derived)
    base_train = base_content["model"]["train_config"].pop("init_args")
    derived_train = derived_content["model"]["train_config"].pop("init_args")

    assert derived_content == base_content  # class paths and the whole model_config
    assert set(derived_train) == set(base_train)
    changes = {key: value for key, value in derived_train.items() if base_train[key] != value}
    assert changes == role(Path(derived).stem)
    load_configs(CONFIGS / derived)


def test_wandb_run_is_named_after_the_file() -> None:
    """The W&B run of every YAML, of EoDT and of the baseline, is the name of the file: the WANDB_RUN_ID of train.sh."""
    paths = sorted((CONFIGS / "eodt").glob("*.yaml")) + sorted((CONFIGS / "baseline").glob("*.yaml"))

    assert any(path.parent.name == "baseline" for path in paths)
    for path in paths:
        assert load_configs(path)[1].run == path.stem, path.name


@pytest.mark.parametrize("name", ["train.sh", "overfit.sh"])
def test_train_and_overfit_scripts(name: str) -> None:
    """train.sh and overfit.sh take the YAML file as argument and srun gives each process the cores of sbatch.

    Their usage comments are copied as they are on the login node: every YAML file they name exists and loads.
    """
    lines = (ROOT / "scripts" / "leonardo" / name).read_text(encoding="utf-8").splitlines()
    comments = "\n".join(line for line in lines if line.startswith("#"))
    code = "\n".join(line for line in lines if not line.startswith("#"))
    paths = re.findall(r"configs/\S+\.yaml", comments)

    assert {Path(path).parent.name for path in paths} == {"eodt", "baseline"}
    for path in paths:
        load_configs(ROOT / path)
    assert "configs/" not in code  # no YAML file written in the script
    assert re.search(r'^srun --cpus-per-task="\$SLURM_CPUS_PER_TASK" python \S+\.py "\$@"$', code, flags=re.M)


def test_prepare_offline_caches_dinov2() -> None:
    """prepare_offline.sh downloads, then loads offline, the timm and the Hugging Face DINOv2 of the three sizes.

    Its Python code runs here as on the login node, for ViT-S only: first with internet, then with
    ``HF_HUB_OFFLINE=1`` as on a compute node. The Hugging Face weights go through ``load_native_dinov2``, the loader of
    the baseline, and so do DINOv2-B without registers of the upper bound of Table 7 and DINOv2-S without registers of
    RF-DETR Medium as published (rfdetr_medium_gd13.yaml).
    """
    script = (ROOT / "scripts" / "leonardo" / "prepare_offline.sh").read_text(encoding="utf-8")
    # the loop over the sizes and its Python code, between <<'EOF' and EOF
    loop = re.search(
        r"SIZES=\"(?P<sizes>[^\"]*)\"\nfor offline in 0 1; do.*?\n"
        r"    HF_HUB_OFFLINE=\$offline python - \$SIZES <<'EOF'\n(?P<code>.*?)\nEOF\ndone\n",
        script,
        flags=re.DOTALL,
    )
    assert loop is not None
    assert loop["sizes"].split() == ["small", "base", "large"]
    assert "load_native_dinov2(size)" in loop["code"]
    assert 'load_native_dinov2("base", registers=False)' in loop["code"]
    assert 'load_native_dinov2("small", registers=False)' in loop["code"]

    for offline, state in (("0", "downloaded"), ("1", "loaded offline")):
        run = subprocess.run(
            [sys.executable, "-", "small"],
            input=loop["code"],
            env={**os.environ, "HF_HUB_OFFLINE": offline},
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        lines = run.stdout.splitlines()
        assert f"vit_small_patch14_reg4_dinov2: {state}" in lines
        assert f"facebook/dinov2-with-registers-small: {state}" in lines
        assert f"facebook/dinov2-base: {state}" in lines
        assert f"facebook/dinov2-small: {state}" in lines


UNTRAINED_MODELS = {
    "eodt_vitb_576_l2-3_selection.yaml",
    "eodt_vitb_576_l2-3_learned.yaml",
    "eodt_vitl_576_l2-4_selection.yaml",
    "eodt_vitl_576_l2-4_learned.yaml",
    "baseline_vitb_576_2xldec.yaml",
    "baseline_vitb_576_2xldec_nowin.yaml",
    "baseline_vitb_576_2xldec_nowin_noproj.yaml",
    "baseline_vitl_576_2xldec_lrcd1.yaml",
    "baseline_vitl_576_2xldec_nowin_lrcd1.yaml",
    "baseline_vitl_576_2xldec_nowin_noproj_lrcd1.yaml",
    "baseline_vitl_576_maxdec_lrcd1.yaml",
    "baseline_vitl_576_maxdec_noproj_lrcd1.yaml",
    *(f"rfdetr_table7_{size}.yaml" for size in ("xl", "2xl", "max")),
}
# the models of benchmark_debug.sh, in bf16 and in fp16
FP16_MODELS = ["configs/eodt/eodt_vits_576_l2-3_selection.yaml", "configs/baseline/baseline_medium_win.yaml"]
BENCHMARK_VENV = "/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-bench-venv"


def benchmark_lists(script: str) -> dict[str, list[str]]:
    """The lists of models of a benchmark job: MODELS, PUBLISHED and UNTRAINED."""
    lists = {}
    for name in ("MODELS", "UNTRAINED"):
        found = re.search(rf'^{name}="\n(?P<paths>.*?)\n"', script, flags=re.DOTALL | re.M)
        assert found is not None, name
        lists[name] = found["paths"].split()
    published = re.search(r'^PUBLISHED="(?P<names>[^"]*)"', script, flags=re.M)
    assert published is not None
    lists["PUBLISHED"] = published["names"].split()
    return lists


def measure_function(script: str) -> list[str]:
    """The commands of the function ``measure`` of a benchmark job, one per line, without indentation."""
    pattern = r"^measure\(\) \{\n    local name=\$1\n    shift\n(?P<body>.*?)\n\}\n"
    body = re.search(pattern, script, flags=re.DOTALL | re.M)
    assert body is not None
    return [line.strip() for line in body["body"].splitlines()]


def measures(script: str) -> list[str]:
    """The arguments of every call of ``measure`` in a benchmark job, in order."""
    return re.findall(r"^    measure (.*)$", script, flags=re.M)


def _expand_braces(pattern: str) -> list[str]:
    """The words that bash makes of a pattern with braces that are not nested, such as ``a_{1,2}_{b,c}``."""
    parts = [part.split(",") for part in re.split(r"[{}]", pattern)]  # outside the braces there is no comma
    return ["".join(choice) for choice in itertools.product(*parts)]


def latency_map_options(script: str) -> list[str]:
    """Check the command of the latency map in the header of a benchmark job and return its sbatch options.

    It measures 53 models, each once: the 48 YAML files of the map (one factor at a time on ViT-B and ViT-L, selection
    and learned), the 576 px models that they are compared with, and the 2XL of Table 7.
    """
    commands = re.findall(
        r"^#   sbatch (.*)scripts/\w+/benchmark\.sh (configs/(?:.*\\\n#)*.*)$", script, flags=re.M
    )
    assert len(commands) == 1
    options, files = commands[0]
    paths = [path for word in re.sub(r"\\\n#", "", files).split() for path in _expand_braces(word)]
    references = {base for base, _ in LATENCY_ONLY_EODT.values()}

    assert len(LATENCY_ONLY_EODT) == 48 and len(references) == 4
    assert len(paths) == len(set(paths)) == 53
    assert set(paths) == {"configs/baseline/rfdetr_table7_2xl.yaml"} | {
        f"configs/eodt/{name}.yaml" for name in {*LATENCY_ONLY_EODT, *references}
    }
    for path in paths:
        load_configs(ROOT / path)
    return options.split()


def check_list_branch(script: str) -> None:
    """Given YAML files, a full benchmark job checks that they exist before using the GPU and measures only those.

    Through the same ``measure`` as without arguments, and then it stops: no published checkpoints.
    """
    branch = script.index("if [ $# -gt 0 ]")
    assert script.index('[ -f "$yaml" ] || {') < script.index("\nnvidia-smi") < branch
    assert script.index("measure() {") < branch < script.index("for yaml in $MODELS")
    assert [line.strip() for line in list_branch(script).splitlines()] == [
        'for yaml in "$@"; do',
        'measure "$(basename "$yaml" .yaml)" --model "$yaml"',
        "done",
        'echo "records in $OUT"',
        "exit 0",
    ]


def _usage_exports(script: str) -> list[dict[str, str]]:
    """The variables of every ``sbatch --export=ALL,...`` in the usage comment of a script."""
    return [
        dict(item.split("=", 1) for item in exports.split(","))
        for exports in re.findall(r"#   sbatch --export=ALL,(\S+) scripts/", script)
    ]


def test_benchmark_job() -> None:
    """benchmark.sh measures every model of §6 with the protocol given (a100.yaml by default), on a reserved node.

    EoDT and the three rings of the baseline from their YAML files, every published checkpoint of RF-DETR, whose
    weights prepare_offline.sh downloads into RF_HOME with their MD5, and the models without trained weights: EoDT
    selection and learned on ViT-B and ViT-L, the rings of the baselines on ViT-B (decoder of the 2XL) and on ViT-L
    (decoders of the 2XL and of the Max), and the architectures of RF-DETR's Table 7: 24 models. With PROTOCOL_FP16
    every model is measured in fp16 too, right after its run with the protocol (<model>_fp16.json): 48 runs, within
    a limit of 4 hours. The defaults are the first protocol and the venv of training.
    """
    script = (ROOT / "scripts" / "leonardo" / "benchmark.sh").read_text(encoding="utf-8")
    lists = benchmark_lists(script)
    prepare = (ROOT / "scripts" / "leonardo" / "prepare_offline.sh").read_text(encoding="utf-8")

    assert "#SBATCH --exclusive" in script and "#SBATCH --qos" not in script  # reserved node, normal queue
    assert "PROTOCOL=${PROTOCOL:-configs/benchmark/a100.yaml}" in script
    assert "PROTOCOL_FP16=${PROTOCOL_FP16:-}" in script and "#SBATCH --time=04:00:00\n" in script
    assert measure_function(script) == [
        'srun python scripts/eodt/benchmark.py run "$PROTOCOL" "$@" --output "$OUT/$name.json"',
        'if [ -n "$PROTOCOL_FP16" ]; then',
        'srun python scripts/eodt/benchmark.py run "$PROTOCOL_FP16" "$@" --output "$OUT/${name}_fp16.json"',
        "fi",
    ]
    assert measures(script) == [
        '"$name" --model "$yaml" "${weights[@]}"',
        '"rfdetr_$size" --published "$size"',
        '"$(basename "$yaml" .yaml)" --model "$yaml"',
    ]
    assert "FP16_MODELS" not in script and script.count("srun ") == 2  # every run goes through measure
    paths = lists["MODELS"]
    assert {Path(path).parent.name for path in paths} == {"eodt", "baseline"}
    assert {Path(path).name for path in paths if "baseline" in path} == {
        f"baseline_medium_{ring}.yaml" for ring in ("win", "nowin", "nowin_noproj")
    }
    assert {Path(path).name for path in lists["UNTRAINED"]} == UNTRAINED_MODELS
    assert len(paths) + len(lists["PUBLISHED"]) + len(lists["UNTRAINED"]) == 24
    for path in paths + lists["UNTRAINED"]:
        load_configs(ROOT / path)
    assert lists["PUBLISHED"] == list(PUBLISHED)
    assert "for name in PUBLISHED:" in prepare and ".md5_hash" in prepare
    assert "python scripts/eodt/cuda_env.py" in script
    # the usage of the new protocol: its YAML files, the venv of the benchmark and no cuda module
    assert _usage_exports(script) == [
        {
            "PROTOCOL": "configs/benchmark/a100_cudagraphs.yaml",
            "PROTOCOL_FP16": "configs/benchmark/a100_cudagraphs_fp16.yaml",
            "EODT_VENV": BENCHMARK_VENV,
            "EODT_MODULES": "python",
        },
        {"CHECKPOINT": "last_ema.pth"},
    ]
    for path in ("configs/benchmark/a100_cudagraphs.yaml", "configs/benchmark/a100_cudagraphs_fp16.yaml"):
        assert (ROOT / path).exists()
    env = (ROOT / "scripts" / "leonardo" / "env.sh").read_text(encoding="utf-8")
    assert "export RF_HOME=$WORK_DIR/rfdetr_cache" in env


def test_benchmark_job_with_a_list() -> None:
    """Given YAML files, benchmark.sh measures only those, each with PROTOCOL and then, if given, with PROTOCOL_FP16."""
    check_list_branch((ROOT / "scripts" / "leonardo" / "benchmark.sh").read_text(encoding="utf-8"))


def test_latency_map_command() -> None:
    """The command in the header measures the latency map with the current protocol in one job of the normal queue.

    The same models as on Legion, with the environment of the full job and a limit of 5:45 hours for 106 runs.
    """
    script = (ROOT / "scripts" / "leonardo" / "benchmark.sh").read_text(encoding="utf-8")
    time, exports = latency_map_options(script)

    assert time == "--time=05:45:00"  # 65831105: 26 runs in 1:04 hours
    full_job = _usage_exports(script)[0]
    assert exports == "--export=ALL," + ",".join(f"{key}={value}" for key, value in full_job.items())


def test_env_defaults_are_those_of_training() -> None:
    """env.sh loads python and cuda and the venv of training unless EODT_MODULES and EODT_VENV say otherwise."""
    env = (ROOT / "scripts" / "leonardo" / "env.sh").read_text(encoding="utf-8")

    assert "module load ${EODT_MODULES:-python cuda}\n" in env
    assert "source ${EODT_VENV:-/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-venv}/bin/activate\n" in env


def test_benchmark_debug_job() -> None:
    """benchmark_debug.sh tries the new protocol in the debug queue (≤ 30 min) with the venv of the benchmark.

    Reserved node as the full job, python module only (no cuda), the CUDA libraries that PyTorch loads, the diagnosis of
    RF-DETR's code before the two fixes, then EoDT-S selection, baseline_medium_win and the published Medium in bf16 and
    the first two in fp16.
    """
    script = (ROOT / "scripts" / "leonardo" / "benchmark_debug.sh").read_text(encoding="utf-8")
    time = re.search(r"#SBATCH --time=(\d+):(\d+):(\d+)", script)
    models = re.search(r'^MODELS="\n(?P<paths>.*?)\n"', script, flags=re.DOTALL | re.M)

    assert "#SBATCH --qos=boost_qos_dbg" in script and "#SBATCH --exclusive" in script
    assert "#SBATCH --gres=gpu:1" in script and "#SBATCH --cpus-per-task=8" in script
    assert time is not None and int(time[1]) * 60 + int(time[2]) <= 30
    assert f"export EODT_VENV={BENCHMARK_VENV}\n" in script and "export EODT_MODULES=python\n" in script
    assert script.index("export EODT_VENV") < script.index("source ")
    assert "PROTOCOL=configs/benchmark/a100_cudagraphs.yaml\n" in script
    assert "PROTOCOL_FP16=configs/benchmark/a100_cudagraphs_fp16.yaml\n" in script
    assert "python scripts/eodt/cuda_env.py" in script and "which gcc" in script
    assert "diagnose_compile.py $PROTOCOL --cases c2f_original proposals_original" in script
    assert models is not None and models["paths"].split() == FP16_MODELS
    assert "--published medium" in script and "_fp16.json" in script
    for path in models["paths"].split():
        load_configs(ROOT / path)


def list_branch(script: str) -> str:
    """The body of the branch of a benchmark job that measures only the YAML files given as arguments."""
    branch = re.search(r"^if \[ \$# -gt 0 \]; then\n(?P<body>.*?)\nfi\n", script, flags=re.DOTALL | re.M)
    assert branch is not None
    return branch["body"]


def test_benchmark_debug_job_with_a_list() -> None:
    """Given YAML files, benchmark_debug.sh checks that they exist before using the GPU and measures only those models.

    In bf16 with the protocol of the job, one process each, then it stops: no diagnosis, published Medium or fp16. The
    YAML files of its usage example exist.
    """
    script = (ROOT / "scripts" / "leonardo" / "benchmark_debug.sh").read_text(encoding="utf-8")
    body = list_branch(script)
    usage = re.findall(r"^#   sbatch scripts/leonardo/benchmark_debug.sh (\S.*)$", script, flags=re.M)

    assert script.index('[ -f "$yaml" ] || {') < script.index("nvidia-smi") < script.index("if [ $# -gt 0 ]")
    assert script.index("if [ $# -gt 0 ]") < script.index("diagnose_compile.py")
    assert 'for yaml in "$@"; do' in body and body.rstrip().endswith("exit 0")
    assert 'srun python scripts/eodt/benchmark.py run $PROTOCOL --model "$yaml"' in body
    assert "FP16" not in body and "--published" not in body
    assert len(usage) == 1
    for path in usage[0].split():
        load_configs(ROOT / path)


def test_eval_published_job() -> None:
    """eval_published.sh runs a YAML file of configs/eval/, given as argument, in the debug queue (1 GPU, ≤ 30 min).

    Its usage comment lists every YAML file for Leonardo in configs/eval/ (all but the local ones). The published
    checkpoints come from RF_HOME, where prepare_offline.sh downloads every published checkpoint; a trained model from
    the last_ema.pth in the output_dir of its run.
    """
    script = (ROOT / "scripts" / "leonardo" / "eval_published.sh").read_text(encoding="utf-8")
    time = re.search(r"#SBATCH --time=(\d+):(\d+):(\d+)", script)
    usage = re.findall(r"#   sbatch scripts/leonardo/eval_published.sh (\S+)", script)
    leonardo_yamls = sorted(
        f"configs/eval/{path.name}" for path in (CONFIGS / "eval").glob("*.yaml") if not path.stem.endswith("_local")
    )

    assert "#SBATCH --qos=boost_qos_dbg" in script and "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --nodes=1" in script and "#SBATCH --cpus-per-task=8" in script
    assert time is not None and int(time[1]) * 60 + int(time[2]) <= 30
    assert "CONFIG=$1" in script and 'srun python scripts/eodt/evaluate_published.py "$CONFIG"' in script
    assert sorted(usage) == leonardo_yamls
    prepare = (ROOT / "scripts" / "leonardo" / "prepare_offline.sh").read_text(encoding="utf-8")
    assert "for name in PUBLISHED:" in prepare
    for path in leonardo_yamls:
        content = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        assert content["devices"] == 1 and content["num_workers"] <= 7, path  # one of the 8 cores for the main process
        for model in content["models"]:
            if model["published"] is not None:
                assert model["published"] in PUBLISHED, path
            else:
                assert model["checkpoint"] == f"{RUNS}/{Path(model['experiment_yaml']).stem}/last_ema.pth", path


def test_eval_published_job_needs_its_yaml() -> None:
    """Without the YAML file as argument eval_published.sh stops with its usage, before touching the environment.

    Checked on the text: on Windows the ``bash`` on the PATH can be WSL's, which does not see this folder.
    """
    script = (ROOT / "scripts" / "leonardo" / "eval_published.sh").read_text(encoding="utf-8")
    guard = (
        'if [ $# -ne 1 ]; then\n    echo "usage: sbatch scripts/leonardo/eval_published.sh configs/eval/<file>.yaml" >&2\n'
        "    exit 2\nfi\nCONFIG=$1\n"
    )

    assert guard in script
    assert script.index(guard) < script.index("source ") < script.index("srun ")


def test_scripts_have_unix_line_endings() -> None:
    """The scripts for Leonardo keep Unix line endings even when written on Windows."""
    scripts = sorted((ROOT / "scripts" / "leonardo").glob("*.sh"))

    assert {script.name for script in scripts} == {
        "audit_debug.sh",
        "benchmark.sh",
        "benchmark_debug.sh",
        "env.sh",
        "eval_published.sh",
        "overfit.sh",
        "prepare_offline.sh",
        "train.sh",
    }
    for script in scripts:
        assert b"\r\n" not in script.read_bytes(), script.name
