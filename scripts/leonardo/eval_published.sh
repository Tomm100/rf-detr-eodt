#!/bin/bash
#SBATCH --job-name=eodt_eval_published
#SBATCH --account=IscrC_EoDT
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/IscrC_EoDT/tcentonz/runs/slurm/%x-%j.out
#
# Evaluation without training on COCO val2017 of the models of a YAML file of configs/eval/: the validation of our runs
# and RF-DETR's CocoEvaluator on the annotation file, on the same predictions. From the code folder on the login node,
# after prepare_offline.sh (which puts RF-DETR's published checkpoints into RF_HOME):
#
#   sbatch scripts/leonardo/eval_published.sh configs/eval/rfdetr_medium_val2017.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_vits.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_vitl.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_upperbound.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_medium_gd13.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_vitl_learned.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_vitl_selection_fp32.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase1_vits.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase1_vitl.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase1_vitb.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase1_groupdetr.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase2_vitb.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase2_vitl.yaml
#   sbatch scripts/leonardo/eval_published.sh configs/eval/runs_phase2_vitb_input_seed.yaml
#
# The record goes to runs/eval_published/<job id>/<YAML name>.json, the tables to the SLURM output. A model that fails
# is recorded with its error, the others are still evaluated, and the job ends with an error. The same holds for a run
# still in progress, whose last_ema.pth does not exist yet: RF-DETR writes it when the training ends.
# Time limit: each model takes a pass over the 5000 images and its evaluations, after about a minute of start-up.
# Estimated from the time per training step of the runs (the forward of the evaluation about 1/3 of a step), plus ~1.5
# min of metrics and ~1 min to build each model: rfdetr_medium_val2017 (3 passes) ~15 min, runs_vits (4 ViT-S) ~12-15
# min, runs_vitl (3 ViT-L) ~13-16 min, runs_upperbound (2XL at 880, Max at 828) ~9-12 min, runs_medium_gd13 (one
# Medium, first group only) ~4-5 min, runs_vitl_learned and runs_vitl_selection_fp32 (one ViT-L, bf16 and fp32) ~5-6
# min (4.5 measured in job 66625356). The nine runs of phase 1 would take ~31 min in one job, so they are in four
# files: runs_phase1_vits (2 ViT-S) ~7 min, runs_phase1_vitl (2 ViT-L) ~9 min, runs_phase1_vitb (3 ViT-B) ~11 min,
# runs_phase1_groupdetr (2 Medium) ~8 min. The ten of phase 2 are in three: runs_phase2_vitb (3 ViT-B) ~11 min,
# runs_phase2_vitl (3 ViT-L) ~13 min, runs_phase2_vitb_input_seed (4 ViT-B, one at 880 px) ~15 min. All within the 30
# of the debug queue.
set -eo pipefail
if [ $# -ne 1 ]; then
    echo "usage: sbatch scripts/leonardo/eval_published.sh configs/eval/<file>.yaml" >&2
    exit 2
fi
CONFIG=$1
source /leonardo_work/IscrC_EoDT/tcentonz/rf-detr-eodt/scripts/leonardo/env.sh

OUT=$WORK_DIR/runs/eval_published/$SLURM_JOB_ID

nvidia-smi
srun python scripts/eodt/evaluate_published.py "$CONFIG" --output "$OUT/$(basename "$CONFIG" .yaml).json"
