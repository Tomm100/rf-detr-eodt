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
# Evaluation without training on COCO val2017 of RF-DETR's published Medium and of our trained baseline
# baseline_medium_win_lrcd1, with the settings of configs/eval/rfdetr_medium_val2017.yaml: the validation of our runs
# and RF-DETR's CocoEvaluator on the annotation file, on the same predictions. From the code folder on the login node,
# after prepare_offline.sh (which puts rf-detr-medium.pth into RF_HOME):
#
#   sbatch scripts/leonardo/eval_published.sh
#
# The record goes to runs/eval_published/<job id>/eval.json, the table to the SLURM output.
# Time limit: three passes over the 5000 images (Medium in bf16 and fp32, baseline in bf16), each followed by two
# official evaluations; about 15 minutes, within the 30 of the debug queue.
set -eo pipefail
source /leonardo_work/IscrC_EoDT/tcentonz/rf-detr-eodt/scripts/leonardo/env.sh

CONFIG=configs/eval/rfdetr_medium_val2017.yaml
OUT=$WORK_DIR/runs/eval_published/$SLURM_JOB_ID

nvidia-smi
srun python scripts/eodt/evaluate_published.py $CONFIG --output "$OUT/eval.json"
