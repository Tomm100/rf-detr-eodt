#!/bin/bash
#SBATCH --job-name=eodt_benchmark
#SBATCH --account=IscrC_EoDT
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/leonardo_work/IscrC_EoDT/tcentonz/runs/slurm/%x-%j.out
#
# Latency benchmark of EODT_SPEC.md §6 (step 13). It measures every model on one A100 with the protocol of a YAML file
# of configs/benchmark/. The node is reserved (--exclusive), so no other job shares it. Each model runs in its own
# process, one after the other: EoDT, the rings of the baseline, RF-DETR's published checkpoints, then the models
# without trained weights (EoDT selection and learned on ViT-B and ViT-L; the rings of the baselines on ViT-B with the
# decoder of the 2XL and on ViT-L with the decoders of the 2XL and of the Max; the architectures XL, 2XL and Max of
# RF-DETR's Table 7): 24 models. From the code folder on the login node, after prepare_offline.sh:
#
#   sbatch scripts/leonardo/benchmark.sh
#
# measures them with the first protocol, configs/benchmark/a100.yaml (PyTorch 2.6, no CUDA graphs). The protocol with
# the compiler settings of Niccolò needs the venv of the benchmark (PyTorch 2.14.1, requirements-benchmark.txt) and the
# python module only; PROTOCOL_FP16 measures every model in fp16 too, right after its run with the protocol, so that the
# two precisions of a model are measured close in time (<model>_fp16.json):
#
#   sbatch --export=ALL,PROTOCOL=configs/benchmark/a100_cudagraphs.yaml,PROTOCOL_FP16=configs/benchmark/a100_cudagraphs_fp16.yaml,EODT_VENV=/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-bench-venv,EODT_MODULES=python scripts/leonardo/benchmark.sh
#
# Old and new protocol on the same A100 separate the effect of the protocol from that of the GPU (Legion's H200,
# scripts/legion/benchmark.sh). Latency does not depend on the weights. CHECKPOINT is the name of a trained checkpoint
# inside the output_dir of every experiment; if it is set, every trained model loads it (it must exist for all of them):
#
#   sbatch --export=ALL,CHECKPOINT=last_ema.pth scripts/leonardo/benchmark.sh
#
# The EoDT checkpoints in the output_dir of MODELS were trained with timm's ViT, before the audit of 07/12/2026: they
# do not load in the current code (scripts/eodt/convert_checkpoint.py converts them, and a selection one computes the
# same only at commit ad16dd91). Without CHECKPOINT every model is measured with the current code.
#
# With experiment YAML files as arguments it measures only those models, each with PROTOCOL and then, if given, with
# PROTOCOL_FP16: no published checkpoint, and CHECKPOINT does not apply. The latency map of EoDT, the same 53 models as
# on Legion (scripts/legion/benchmark.sh): one factor at a time (L2, number of queries, resolution at patch 16, the
# same 1296 tokens at patch 14 and 20, the input of the 2XL) on ViT-B and ViT-L, selection and learned, with the 576 px
# models that it starts from and the 2XL of Table 7. One job, so every model is on the same reserved node: the small
# effects (L2, number of queries) are read here and not on Legion's shared node (§6). 106 runs:
#
#   sbatch --time=05:45:00 --export=ALL,PROTOCOL=configs/benchmark/a100_cudagraphs.yaml,PROTOCOL_FP16=configs/benchmark/a100_cudagraphs_fp16.yaml,EODT_VENV=/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-bench-venv,EODT_MODULES=python scripts/leonardo/benchmark.sh configs/baseline/rfdetr_table7_2xl.yaml \
#       configs/eodt/eodt_vitb_{576_l2-3,576_l2-2,576_l2-4,576_l2-6}_{selection,learned}.yaml \
#       configs/eodt/eodt_vitb_576_l2-3_{q100,q200,q250}_{selection,learned}.yaml \
#       configs/eodt/eodt_vitb_{512,640,704,504p14,720p20,880p20}_l2-3_{selection,learned}.yaml \
#       configs/eodt/eodt_vitl_{576_l2-4,576_l2-2,576_l2-3,576_l2-6}_{selection,learned}.yaml \
#       configs/eodt/eodt_vitl_576_l2-4_{q100,q200,q250}_{selection,learned}.yaml \
#       configs/eodt/eodt_vitl_{512,640,704,504p14,720p20,880p20}_l2-4_{selection,learned}.yaml
#
# The records go to runs/benchmark/<job id>/<model>.json. The test of step 13 runs the job twice with the same protocol
# and compares the two jobs (same parameters and MACs, mean latencies within 2%):
#
#   python scripts/eodt/benchmark.py compare /leonardo_work/IscrC_EoDT/tcentonz/runs/benchmark/<job 1> \
#       /leonardo_work/IscrC_EoDT/tcentonz/runs/benchmark/<job 2>
#
# Time limit: each run has two compilations (the second for the check with the same top-Q) and 500 + 5000 forward
# passes. With a100.yaml it took 2-2.7 minutes (30 minutes for 14 models on 12/11/2026, 45 for 17 on 16/11/2026), with
# a100_cudagraphs.yaml ~2.5 (job 65831105: 26 runs in 1:04 hours). The 48 runs of the 24 models take ~2 hours, within
# the 4 of the script; the 106 of the latency map ~4:25 hours, hence --time=05:45:00.
set -eo pipefail
source /leonardo_work/IscrC_EoDT/tcentonz/rf-detr-eodt/scripts/leonardo/env.sh

PROTOCOL=${PROTOCOL:-configs/benchmark/a100.yaml}
PROTOCOL_FP16=${PROTOCOL_FP16:-}
OUT=$WORK_DIR/runs/benchmark/$SLURM_JOB_ID
CHECKPOINT=${CHECKPOINT:-}

MODELS="
configs/eodt/eodt_vits_576_l2-3_selection.yaml
configs/eodt/eodt_vits_576_l2-3_learned.yaml
configs/baseline/baseline_medium_win.yaml
configs/baseline/baseline_medium_nowin.yaml
configs/baseline/baseline_medium_nowin_noproj.yaml
"
PUBLISHED="nano small medium large"
# Without trained weights, so CHECKPOINT does not apply: EoDT and the baselines on ViT-B and ViT-L start from DINOv2,
# RF-DETR's Table 7 has random weights. Once trained, the baselines on ViT-L move to MODELS.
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

# measure <record name> <arguments of benchmark.py that choose the model>: one process with the protocol and, with
# PROTOCOL_FP16, one in fp16 right after it
measure() {
    local name=$1
    shift
    srun python scripts/eodt/benchmark.py run "$PROTOCOL" "$@" --output "$OUT/$name.json"
    if [ -n "$PROTOCOL_FP16" ]; then
        srun python scripts/eodt/benchmark.py run "$PROTOCOL_FP16" "$@" --output "$OUT/${name}_fp16.json"
    fi
}

nvidia-smi
python scripts/eodt/cuda_env.py
echo "protocol: $PROTOCOL ${PROTOCOL_FP16:+(fp16: $PROTOCOL_FP16)}"
if [ $# -gt 0 ]; then
    for yaml in "$@"; do
        measure "$(basename "$yaml" .yaml)" --model "$yaml"
    done
    echo "records in $OUT"
    exit 0
fi
for yaml in $MODELS; do
    name=$(basename "$yaml" .yaml)
    weights=()
    if [ -n "$CHECKPOINT" ]; then
        weights=(--checkpoint "$WORK_DIR/runs/$name/$CHECKPOINT")
    fi
    measure "$name" --model "$yaml" "${weights[@]}"
done
for size in $PUBLISHED; do
    measure "rfdetr_$size" --published "$size"
done
for yaml in $UNTRAINED; do
    measure "$(basename "$yaml" .yaml)" --model "$yaml"
done
echo "records in $OUT"
