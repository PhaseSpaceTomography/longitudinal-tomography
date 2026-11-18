"""Module containing the kick-and-drift algorithm with CUDA kernels.

:Author(s): **Bernardo Abreu Figueiredo**
"""
from __future__ import annotations

import cupy as cp
import logging
from typing import TYPE_CHECKING
from ..utils.tomo_config import GPUDev

if TYPE_CHECKING:
    from typing import Callable

    from cupy.typing import NDArray as CPArray
    from numpy.typing import NDArray as NPArray

log = logging.getLogger(__name__)

gpu_dev = GPUDev.get_gpu_dev()
block_size = gpu_dev.block_size

def refresh_kernels():
    global kick_drift_up_turns, kick_drift_down_turns
    gpu_dev = GPUDev.get_gpu_dev()
    kick_drift_up_turns = gpu_dev.kd_mod.get_function("kick_drift_up_turns")
    kick_drift_down_turns = gpu_dev.kd_mod.get_function("kick_drift_down_turns")

def kick_drift_up_whole(dphi: CPArray, denergy: CPArray, xp: CPArray, yp: CPArray, drift_coef: CPArray,
                        rfv1: CPArray, rfv2: CPArray, phi0: CPArray, phi12: CPArray, h_ratio: float,
                        n_particles: int, acc_kick: CPArray, turn: int, nturns: int, dturns: int, profile: int) -> None:
    kick_drift_up_turns(args=(dphi, denergy, xp, yp, drift_coef, rfv1, rfv2,
                            phi0, phi12, h_ratio, n_particles, acc_kick,
                            turn, nturns, dturns, profile),
                        block=block_size, grid=(int(n_particles / block_size[0] + 1), 1, 1))

def kick_drift_down_whole(dphi: CPArray, denergy: CPArray, xp: CPArray, yp: CPArray, drift_coef: CPArray,
                        rfv1: CPArray, rfv2: CPArray, phi0: CPArray, phi12: CPArray, h_ratio: float,
                        n_particles: int, acc_kick: CPArray, turn: int, dturns: int, profile: int) -> None:
    kick_drift_down_turns(args=(dphi, denergy, xp, yp, drift_coef, rfv1, rfv2,
                            phi0, phi12, h_ratio, n_particles, acc_kick,
                            turn, dturns, profile),
                        block=block_size, grid=(int(n_particles / block_size[0] + 1), 1, 1))

def kick_and_drift_cuda(xp: CPArray, yp: CPArray,
                   denergy: CPArray, dphi: CPArray,
                   rfv1: NPArray, rfv2: NPArray,
                   phi0: NPArray,
                   deltaE0: NPArray,
                   drift_coef: NPArray,
                   phi12: float,
                   h_ratio: float,
                   dturns: int,
                   rec_prof: int,
                   deltaturn: int,
                   nturns: int,
                   nparts: int,
                   ftn_out: bool,
                   callback: Callable[[int, int], None] | None
                   ) -> tuple[CPArray, CPArray]:
    phi12_arr = cp.full(nturns+1, phi12)
    # Preparation end

    profile = rec_prof
    turn = rec_prof * dturns + deltaturn

    if deltaturn < 0:
        profile -= 1

    # Value-based copy to avoid side-effects
    xp[profile] = cp.copy(dphi)
    yp[profile] = cp.copy(denergy)

    kick_drift_up_whole(dphi, denergy, xp, yp, drift_coef, rfv1, rfv2,
                        phi0, phi12_arr, h_ratio, nparts, deltaE0,
                        turn, nturns, dturns, profile)

    profile = rec_prof
    turn = rec_prof * dturns


    if profile > 0:
        # going back to initial coordinates
        dphi = cp.copy(xp[rec_prof])
        denergy = cp.copy(yp[rec_prof])

        kick_drift_down_whole(dphi, denergy, xp, yp, drift_coef, rfv1, rfv2,
                        phi0, phi12_arr, h_ratio, nparts, deltaE0,
                        turn, dturns, profile)

refresh_kernels()