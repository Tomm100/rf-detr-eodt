#!/bin/bash
#SBATCH --job-name=eodt_benchmark
#SBATCH --account=IscrC_EoDT
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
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
# python module only; PROTOCOL_FP16 adds EoDT-S selection and baseline_medium_win in fp16 (<model>_fp16.json):
#
#   sbatch --export=ALL,PROTOCOL=configs/benchmark/a100_cudagraphs.yaml,PROTOCOL_FP16=configs/benchmark/a100_cudagraphs_fp16.yaml,EODT_VENV=/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-bench-venv,EODT_MODULES=python scripts/leonardo/benchmark.sh
#
# Old and new protocol on the same A100 separate the effect of the protocol from that of the GPU (Legion's H200,
# scripts/legion/benchmark.sh). Latency does not depend on the weights. CHECKPOINT is the name of a trained checkpoint
# inside the output_dir of every experiment; if it is set, every trained model loads it (it must exist for all of them):
#
#   sbatch --export=ALL,CHECKPOINT=last_ema.pth scripts/leonardo/benchmark.sh
#
# The records go to runs/benchmark/<job id>/<model>.json. The test of step 13 runs the job twice with the same protocol
# and compares the two jobs (same parameters and MACs, mean latencies within 2%):
#
#   python scripts/eodt/benchmark.py compare /leonardo_work/IscrC_EoDT/tcentonz/runs/benchmark/<job 1> \
#       /leonardo_work/IscrC_EoDT/tcentonz/runs/benchmark/<job 2>
#
# Time limit: 24 models (+ 2 in fp16), each with two compilations (the second for the check with the same top-Q) and
# 500 + 5000 forward passes. The job of 12/11/2026 took 30 minutes for 14 models with a100.yaml, about 2 minutes per
# model: ~55 minutes for 26. With CUDA graphs and combo kernels the compilation is longer and still unmeasured (see the
# job of benchmark_debug.sh): 3 hours leave a margin of 3x.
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
# fp16 with PROTOCOL_FP16, for the comparison with Niccolò's precision
FP16_MODELS="
configs/eodt/eodt_vits_576_l2-3_selection.yaml
configs/baseline/baseline_medium_win.yaml
"

nvidia-smi
python scripts/eodt/cuda_env.py
echo "protocol: $PROTOCOL ${PROTOCOL_FP16:+(fp16: $PROTOCOL_FP16)}"
for yaml in $MODELS; do
    name=$(basename "$yaml" .yaml)
    weights=()
    if [ -n "$CHECKPOINT" ]; then
        weights=(--checkpoint "$WORK_DIR/runs/$name/$CHECKPOINT")
    fi
    srun python scripts/eodt/benchmark.py run "$PROTOCOL" --model "$yaml" "${weights[@]}" --output "$OUT/$name.json"
done
for size in $PUBLISHED; do
    srun python scripts/eodt/benchmark.py run "$PROTOCOL" --published "$size" --output "$OUT/rfdetr_$size.json"
done
for yaml in $UNTRAINED; do
    srun python scripts/eodt/benchmark.py run "$PROTOCOL" --model "$yaml" --output "$OUT/$(basename "$yaml" .yaml).json"
done
if [ -n "$PROTOCOL_FP16" ]; then
    for yaml in $FP16_MODELS; do
        name=$(basename "$yaml" .yaml)
        weights=()
        if [ -n "$CHECKPOINT" ]; then
            weights=(--checkpoint "$WORK_DIR/runs/$name/$CHECKPOINT")
        fi
        srun python scripts/eodt/benchmark.py run "$PROTOCOL_FP16" --model "$yaml" "${weights[@]}" \
            --output "$OUT/${name}_fp16.json"
    done
fi
echo "records in $OUT"
