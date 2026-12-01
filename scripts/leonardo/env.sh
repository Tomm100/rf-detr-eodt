# Environment of the EoDT jobs on Leonardo (EODT_SPEC.md §11), sourced by the other scripts of this folder.
# The compute nodes have no internet: the DINOv2 weights are read from HF_HOME and RF-DETR's published checkpoints
# from RF_HOME, both filled on the login node by prepare_offline.sh, and W&B writes offline into the output_dir of the
# run, to be synced from the login node.

WORK_DIR=/leonardo_work/IscrC_EoDT/tcentonz
CODE_DIR=$WORK_DIR/rf-detr-eodt

# Modules and venv: by default those of training and evaluation (PyTorch 2.6, requirements-eodt.txt). The latency
# benchmark with PyTorch 2.14 sets EODT_VENV to its own venv and EODT_MODULES to python only: its wheels bring their
# own CUDA libraries and triton its own ptxas, so the cuda module would only add the system's ones to LD_LIBRARY_PATH.
module load ${EODT_MODULES:-python cuda}
# The venv is on $FAST: on $WORK importing transformers (hundreds of small files) took ~3 min per process on a
# compute node, on $FAST ~25 s (measured on 05/11/2026, EODT_SPEC.md §11).
source ${EODT_VENV:-/leonardo_scratch/fast/IscrC_EoDT/tcentonz/eodt-venv}/bin/activate
cd "$CODE_DIR"

export HF_HOME=$WORK_DIR/hf_cache  # on $WORK, not on $HOME, which is small
export HF_HUB_OFFLINE=1
export RF_HOME=$WORK_DIR/rfdetr_cache  # RF-DETR's published checkpoints, for the latency benchmark (§6)
export WANDB_MODE=offline
# W&B team of the academic org tom100-politecnico-di-torino-org: explicit, because the default entity of the account
# is another team (EODT_SPEC.md §7.3)
export WANDB_ENTITY=tom100-politecnico-di-torino
export PYTHONUNBUFFERED=1  # logs reach the SLURM output while the job runs
