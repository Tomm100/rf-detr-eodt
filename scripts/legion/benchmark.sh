#!/bin/bash
#SBATCH --job-name=eodt_benchmark
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/tcentonze/runs/slurm/%x-%j.out
#
# Latency benchmark of EODT_SPEC.md §6 on one H200 of Legion, with the compiler settings of Niccolò
# (configs/benchmark/h200.yaml) and PyTorch 2.14.1 + cu126 (conda environment ~/envs/eodt-bench, env.sh). The same 24
# models as scripts/leonardo/benchmark.sh, each in its own process, and each also in fp16 right after
# (configs/benchmark/h200_fp16.yaml, <model>_fp16.json): 48 runs. From ~/rf-detr-eodt on the login node, after
# prepare_offline.sh:
#
#   sbatch scripts/legion/benchmark.sh
#
# Resources: the node has 8 H200, 128 logical CPUs (2 sockets x 32 physical cores x 2 threads) and ~2 TB of RAM, shared
# by the whole university. The job asks for one GPU and its share of the node, 16 logical CPUs (8 physical cores,
# exclusive to the job with cons_tres, CR_CORE_MEMORY and ConstrainCores) and 64 GB, without --exclusive and without
# --account. num_workers stays 7 as on Leonardo, so that the main process that times has free cores. Other jobs on the
# other GPUs share memory bandwidth and PCIe: the measures can be noisier than on Leonardo's reserved node, and the
# test of step 13 (two jobs, mean latencies within 2%) measures it.
#
# Time limit: 4 hours, provisional, the same as scripts/leonardo/benchmark.sh (rough estimate: ~3-3.5 minutes per run,
# ~2.5-3 hours for the 48 runs). When a full benchmark with the new protocol gives the real times, lower it on the
# job waiting in the queue, since a shorter limit enters the queue earlier (the partition allows 1 day):
#
#   scontrol update JobId=<job id> TimeLimit=<hh:mm:ss>
#
# With experiment YAML files as arguments it measures only those models with h200.yaml, and nothing else (no published
# checkpoints, no fp16): for instance the latency map of EoDT with the 2XL. Pass a short time limit on the command line:
#
#   sbatch --time=02:00:00 scripts/legion/benchmark.sh configs/baseline/rfdetr_table7_2xl.yaml configs/eodt/eodt_vitl_880p20_l2-4_selection.yaml
#
# The records go to ~/runs/benchmark/<job id>/<model>.json; the test of step 13 compares two jobs:
#
#   python scripts/eodt/benchmark.py compare ~/runs/benchmark/<job 1> ~/runs/benchmark/<job 2>
set -eo pipefail
source "$HOME/rf-detr-eodt/scripts/legion/env.sh"

PROTOCOL=configs/benchmark/h200.yaml
PROTOCOL_FP16=configs/benchmark/h200_fp16.yaml
OUT=$WORK_DIR/runs/benchmark/$SLURM_JOB_ID

# The same lists of scripts/leonardo/benchmark.sh (checked by tests/eodt/test_legion_files.py)
MODELS="
configs/eodt/eodt_vits_576_l2-3_selection.yaml
configs/eodt/eodt_vits_576_l2-3_learned.yaml
configs/baseline/baseline_medium_win.yaml
configs/baseline/baseline_medium_nowin.yaml
configs/baseline/baseline_medium_nowin_noproj.yaml
"
PUBLISHED="nano small medium large"
UNTRAINED="
configs/eodt/eodt_vitb_576_l2-3_selection.yaml
configs/eodt/eodt_vitb_576_l2-3_learned.yaml
configs/eodt/eodt_vitl_576_l2-4_selection.yaml
configs/eodt/eodt_vitl_576_l2-4_learned.yaml
configs/baseline/baseline_vitb_576_2xldec.yaml
configs/baseline/baseline_vitb_576_2xldec_nowin.yaml
configs/baseline/baseline_vitb_576_2xldec_nowin_noproj.yaml
configs/baseline/baseline_vitl_576_2xldec_lrcd1.yaml
configs/baseline/baseline_vitl_576_2xldec_nowin_lrcd1.yaml
configs/baseline/baseline_vitl_576_2xldec_nowin_noproj_lrcd1.yaml
configs/baseline/baseline_vitl_576_maxdec_lrcd1.yaml
configs/baseline/baseline_vitl_576_maxdec_noproj_lrcd1.yaml
configs/baseline/rfdetr_table7_xl.yaml
configs/baseline/rfdetr_table7_2xl.yaml
configs/baseline/rfdetr_table7_max.yaml
"
# a misspelt file stops the job before the GPU is used
for yaml in "$@"; do
    [ -f "$yaml" ] || { echo "$yaml not found" >&2; exit 1; }
done

nvidia-smi
python scripts/eodt/cuda_env.py
which gcc
gcc --version | head -1
# srun gives each process the cores of sbatch explicitly: recent Slurm versions do not pass --cpus-per-task to srun
RUN=(srun --cpus-per-task="$SLURM_CPUS_PER_TASK" python scripts/eodt/benchmark.py run)
# measure <record name> <arguments of benchmark.py that choose the model>: one process with h200.yaml, then one in
# fp16 right after it, so that the two precisions of a model are measured close in time on the shared node
measure() {
    local name=$1
    shift
    "${RUN[@]}" $PROTOCOL "$@" --output "$OUT/$name.json"
    "${RUN[@]}" $PROTOCOL_FP16 "$@" --output "$OUT/${name}_fp16.json"
}
if [ $# -gt 0 ]; then
    for yaml in "$@"; do
        "${RUN[@]}" $PROTOCOL --model "$yaml" --output "$OUT/$(basename "$yaml" .yaml).json"
    done
    echo "records in $OUT"
    exit 0
fi
for yaml in $MODELS $UNTRAINED; do
    measure "$(basename "$yaml" .yaml)" --model "$yaml"
done
for size in $PUBLISHED; do
    measure "rfdetr_$size" --published "$size"
done
echo "records in $OUT"
