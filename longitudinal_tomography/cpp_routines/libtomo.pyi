from typing import Any, Optional

import numpy
from numpy.typing import NDArray

def back_project(weights: NDArray[numpy.float64],
                 flat_points: NDArray[numpy.int32],
                 flat_profiles: NDArray[numpy.float64],
                 n_particles: int,
                 n_profiles: int) -> NDArray[numpy.float64]:
    ...

def drift(denergy: NDArray[numpy.float64],
          dphi: NDArray[numpy.float64],
          drift_coef: NDArray[numpy.float64], npart: int, turn: int,
          up: bool = ...) -> NDArray[numpy.float64]:
    ...

def drift_down(dphi: NDArray[numpy.float64],
               denergy: NDArray[numpy.float64], drift_coef: float,
               n_particles: int) -> None:
    ...

def drift_up(dphi: NDArray[numpy.float64],
             denergy: NDArray[numpy.float64], drift_coef: float,
             n_particles: int) -> None:
    ...

def kick(machine: object, denergy: NDArray[numpy.float64],
         dphi: NDArray[numpy.float64],
         rfv1: NDArray[numpy.float64],
         rfv2: NDArray[numpy.float64], npart: int, turn: int,
         up: bool = ...) -> NDArray[numpy.float64]:
    ...

def kick_and_drift(*args, **kwargs) -> Any:
    ...

def kick_down(dphi: NDArray[numpy.float64],
              denergy: NDArray[numpy.float64], rfv1: float, rfv2: float,
              phi0: float, phi12: float, h_ratio: float, n_particles: int,
              acc_kick: float) -> None:
    ...

def kick_up(dphi: NDArray[numpy.float64],
            denergy: NDArray[numpy.float64], rfv1: float, rfv2: float,
            phi0: float, phi12: float, h_ratio: float, n_particles: int,
            acc_kick: float) -> None:
    ...

def make_phase_space(xp: NDArray[numpy.int32],
                     yp: NDArray[numpy.int32],
                     weights: NDArray[numpy.float64],
                     n_bins: int) -> NDArray[numpy.float64]:
    ...

def project(flat_rec: NDArray[numpy.float64],
            flat_points: NDArray[numpy.int32],
            weights: NDArray[numpy.float64], n_particles: int,
            n_profiles: int, n_bins: int) -> NDArray[numpy.float64]:
    ...

def reconstruct(xp: NDArray[numpy.int32],
                waterfall: NDArray[numpy.float64], n_iter: int,
                n_bins: int, n_particles: int, n_profiles: int,
                verbose: bool = ...,
                callback: Optional[object] = ...) -> tuple:
    ...

def reconstruct_multi(xpRound0: NDArray[numpy.int32],
                      waterfall: NDArray[numpy.float64],
                      cutleft: NDArray[numpy.int32],
                      cutright: NDArray[numpy.int32],
                      centers: NDArray[numpy.int32],
                      n_iter: int, n_bins: int, n_particles: int,
                      n_profiles: int, n_centers: int,
                      verbose: bool = ...,
                      callback: Optional[object] = ...) -> tuple:
    ...

def set_num_threads(num_threads: int) -> None:
    ...
