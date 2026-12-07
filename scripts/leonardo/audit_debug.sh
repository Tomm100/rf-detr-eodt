#!/bin/bash
#SBATCH --job-name=eodt_audit_debug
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
# Measures of the audit of the differences between EoDT and RF-DETR (D.13), in the debug queue, on a reserved node,
# with the venv and the protocol of benchmark_debug.sh (PyTorch 2.14.1 + cu126, configs/benchmark/a100_cudagraphs.yaml:
# bf16, torch.compile with CUDA graphs, batch 1, 500 warm-up passes, the 5000 images of val2017). Nothing of the models
# is changed. From the code folder on the login node, after prepare_offline.sh:
#
#   sbatch scripts/leonardo/audit_debug.sh vit
#   sbatch scripts/leonardo/audit_debug.sh profile
#   sbatch scripts/leonardo/audit_debug.sh profile configs/eodt/eodt_vits_576_l2-3_selection.yaml configs/baseline/baseline_medium_win_lrcd1.yaml
#   sbatch scripts/leonardo/audit_debug.sh overhead
#
# vit: latency of the ViT alone (scripts/eodt/vit_latency.py), timm's DINOv2 of EoDT against RF-DETR's DINOv2 class of
# the baselines, at 576 px, patch 16, 4 registers, no windows, for ViT-L, ViT-B and ViT-S, the two implementations one
# after the other for each size. Records in runs/audit_debug/<job id>/vit_<size>_<impl>.json.
#
# profile: per-kernel profile with torch.profiler (scripts/eodt/profile_kernels.py) of EoDT-L selection and of the two
# baselines L (2XL decoder with 2 windows, Max decoder with 1 window), or of the experiment YAML files given as
# arguments: compiled as in the protocol, compiled without CUDA graphs, and eager with the time per component.
# Summaries, key_averages tables and traces (Perfetto) in runs/audit_debug/<job id>/profile/.
#
# overhead: where the latency goes beyond the GPU time of the kernels (scripts/eodt/latency_overhead.py, second round of
# the audit, point 5): the compiled model of the protocol, the same GPU work replayed from a CUDA graph captured by hand,
# the replay alone and an empty window, each forward between two synchronizations, then the phases of 50 windows under
# the profiler. For the three models of the profile and for EoDT-S selection and the baseline Medium with windows, or for
# the experiment YAML files given as arguments. Records and traces in runs/audit_debug/<job id>/overhead/.
#
# Time limit: the 30 minutes of the debug queue. vit: about 2-3 minutes per case with a100_cudagraphs.yaml (start-up,
# compilation with CUDA graphs, 5500 passes), ~15 minutes for the six. profile: about 4-5 minutes per model on ViT-L
# (two compilations), ~15 minutes for the three of the default list; at most ~5 models at 576 px per job. overhead:
# about 4-5 minutes per model on ViT-L and 2-3 on ViT-S (two compilations), ~20 minutes for the five of the default list.
set -eo pipefail
MODE=$1
if [ "$MODE" != vit ] && [ "$MODE" != profile ] && [ "$MODE" != overhead ]; then
    echo "usage: sbatch scripts/leonardo/audit_debug.sh vit | profile [experiment YAML files] | overhead [experiment YAML files]" >&2
    exit 2
fi
shift
if [ "$MODE" = vit ] && [ $# -gt 0 ]; then
    echo "audit_debug.sh vit takes no other argument" >&2
    exit 2
fi
# a misspelt file stops the job before the GPU is used
for yaml in "$@"; do
    [ -f "$yaml" ] || { echo "$yaml not found" >&2; exit 1; }
done
export EODT_VENV=/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-bench-venv
export EODT_MODULES=python
source /leonardo_work/IscrC_EoDT/tcentonz/rf-detr-eodt/scripts/leonardo/env.sh

PROTOCOL=configs/benchmark/a100_cudagraphs.yaml
OUT=$WORK_DIR/runs/audit_debug/$SLURM_JOB_ID

nvidia-smi
python scripts/eodt/cuda_env.py
if [ "$MODE" = vit ]; then
    for size in large base small; do
        for impl in timm rfdetr; do
            srun python scripts/eodt/vit_latency.py $PROTOCOL --size $size --impl $impl \
                --output "$OUT/vit_${size}_${impl}.json"
        done
    done
elif [ "$MODE" = profile ]; then
    MODELS="$*"
    if [ -z "$MODELS" ]; then
        MODELS="
configs/eodt/eodt_vitl_576_l2-4_selection.yaml
configs/baseline/baseline_vitl_576_2xldec_lrcd1.yaml
configs/baseline/baseline_vitl_576_maxdec_lrcd1.yaml
"
    fi
    for yaml in $MODELS; do
        srun python scripts/eodt/profile_kernels.py $PROTOCOL --model "$yaml" --output "$OUT/profile"
    done
else
    MODELS="$*"
    if [ -z "$MODELS" ]; then
        MODELS="
configs/eodt/eodt_vitl_576_l2-4_selection.yaml
configs/baseline/baseline_vitl_576_2xldec_lrcd1.yaml
configs/baseline/baseline_vitl_576_maxdec_lrcd1.yaml
configs/eodt/eodt_vits_576_l2-3_selection.yaml
configs/baseline/baseline_medium_win_lrcd1.yaml
"
    fi
    for yaml in $MODELS; do
        srun python scripts/eodt/latency_overhead.py $PROTOCOL --model "$yaml" \
            --output "$OUT/overhead/$(basename "$yaml" .yaml).json"
    done
fi
echo "records in $OUT"
