"""Guard against GPU jobs silently running on CPU."""

import os

import torch


def require_slurm_gpu() -> None:
    """Exit if Slurm assigned a GPU that torch can't use; CPU runs are unaffected."""
    if "SLURM_JOB_GPUS" in os.environ and not torch.cuda.is_available():
        raise SystemExit(
            f"Slurm assigned a GPU on {os.environ.get('SLURMD_NODENAME', 'this node')}, "
            "but torch can't use it"
        )
