#!/bin/bash
#SBATCH --job-name=eodt_benchmark_debug
#SBATCH --account=IscrC_EoDT
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/IscrC_EoDT/tcentonz/runs/slurm/%x-%j.out
#
# Short trial, in the debug queue, of the latency benchmark with the compiler settings of Niccolò (EODT_SPEC.md §6),
# before the full jobs on Leonardo (benchmark.sh with PROTOCOL) and on Legion: venv of the benchmark (PyTorch 2.14.1 +
# cu126, requirements-benchmark.txt) with the python module only, protocol configs/benchmark/a100_cudagraphs.yaml on a
# reserved node, so that its numbers compare with those of a100.yaml. From the code folder on the login node, after
# prepare_offline.sh:
#
#   sbatch scripts/leonardo/benchmark_debug.sh
#
# It prints the CUDA and cuDNN that PyTorch loads, compiles RF-DETR's code before the two fixes of §8 (points 9 and
# 10) to see whether PyTorch 2.14 still needs them, then measures EoDT-S selection, baseline_medium_win and the
# published Medium in bf16, and EoDT-S selection and baseline_medium_win in fp16 (<model>_fp16.json).
# The records go to runs/benchmark_debug/<job id>/<model>.json.
#
# Time limit: the 30 minutes of the debug queue. About 2 minutes per model with a100.yaml (job of 12/11/2026), longer
# compilations with CUDA graphs: ~15-20 minutes for the 5 runs and the two cases of the diagnosis.
set -eo pipefail
export EODT_VENV=/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-bench-venv
export EODT_MODULES=python
source /leonardo_work/IscrC_EoDT/tcentonz/rf-detr-eodt/scripts/leonardo/env.sh

PROTOCOL=configs/benchmark/a100_cudagraphs.yaml
PROTOCOL_FP16=configs/benchmark/a100_cudagraphs_fp16.yaml
OUT=$WORK_DIR/runs/benchmark_debug/$SLURM_JOB_ID
MODELS="
configs/eodt/eodt_vits_576_l2-3_selection.yaml
configs/baseline/baseline_medium_win.yaml
"

nvidia-smi
python scripts/eodt/cuda_env.py
which gcc && gcc --version | head -1 || echo "gcc not found"
# the code of RF-DETR before the fixes: does PyTorch 2.14 still compile it wrongly (C2f) or fail (proposals)?
srun python scripts/leonardo/diagnose_compile.py $PROTOCOL --cases c2f_original proposals_original
for yaml in $MODELS; do
    srun python scripts/eodt/benchmark.py run $PROTOCOL --model "$yaml" --output "$OUT/$(basename "$yaml" .yaml).json"
done
srun python scripts/eodt/benchmark.py run $PROTOCOL --published medium --output "$OUT/rfdetr_medium.json"
for yaml in $MODELS; do
    srun python scripts/eodt/benchmark.py run $PROTOCOL_FP16 --model "$yaml" \
        --output "$OUT/$(basename "$yaml" .yaml)_fp16.json"
done
echo "records in $OUT"
