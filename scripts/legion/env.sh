# Environment of the latency benchmark on Legion (EODT_SPEC.md §6), sourced by the other scripts of this folder.
# Home only, no scratch: code in ~/rf-detr-eodt, COCO val2017 in ~/coco, outputs in ~/runs. The compute nodes may have
# no internet: the DINOv2 weights are read from HF_HOME and RF-DETR's published checkpoints from RF_HOME, both filled
# on the login node by prepare_offline.sh.
#
# The conda environment ~/envs/eodt-bench (Python 3.11 from conda-forge, PyTorch 2.14.1 + cu126 and the rest of
# requirements-benchmark.txt with pip) is activated with the shared miniconda of the cluster, without depending on the
# initialization of the shell. gcc comes from the module of the cluster: triton compiles a small C launcher for every
# kernel.

WORK_DIR=$HOME
CODE_DIR=$WORK_DIR/rf-detr-eodt

module load gcc/12.4.0
source /share/apps/miniconda3/etc/profile.d/conda.sh
conda activate "$HOME/envs/eodt-bench"
cd "$CODE_DIR"

export HF_HOME=$WORK_DIR/hf_cache
export HF_HUB_OFFLINE=1
export RF_HOME=$WORK_DIR/rfdetr_cache  # RF-DETR's published checkpoints, for the latency benchmark (§6)
export PYTHONUNBUFFERED=1  # logs reach the SLURM output while the job runs
