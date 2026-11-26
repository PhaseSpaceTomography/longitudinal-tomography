"""
Macro functions provided for convenience

:Author(s): **Anton Lu**
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from .tracking import Tracking
from .tracking import particles
from . import exceptions as expt
from .tomography import tomography
from .utils import tomo_data as tdata

if TYPE_CHECKING:
    from typing import Callable

    from numpy.typing import NDArray as NPArray

    from .tomography.tomography import Tomography
    from .tracking.machine_base import MachineABC


__all__ = ['track', 'tomogram']


def read_input_file(input_file_path: str) -> tuple[MachineABC, NPArray]:
    """
    Read input file and return a machine and a waterfall

    :param input_file_path: path to input file
    :return: machine and waterfall
    """
    # Builds the machine, treats the raw data and fits synch_part_x if needed
    profiles = tdata.TomographyData.from_file(input_file_path).to_profiles()

    return profiles.machine, profiles.waterfall


def track(machine: MachineABC, reconstruction_idx: int | None = None,
          callback: Callable | None = None) \
        -> tuple[NPArray, NPArray]:

    tracker = Tracking(machine)
    dphi, denergy = tracker.track(reconstruction_idx, callback=callback)
    if tracker.particles.xorigin is None:
        raise expt.CoordinateError('xorigin has not been calculated.')
    if tracker.particles.dEbin is None:
        raise expt.EnergyBinningError('dEbin has not been calculated.')
    xp, yp = particles.physical_to_coords(dphi, denergy, machine,
                                          tracker.particles.xorigin,
                                          tracker.particles.dEbin)
    xp, yp = particles.ready_for_tomography(xp, yp, machine.nbins)

    return xp, yp


def tomogram(waterfall: NPArray, xp: NPArray, yp: NPArray,
             n_iter: int, callback: Callable | None = None) \
        -> Tomography:

    tomo = tomography.Tomography(waterfall, xp, yp)
    tomo.run(n_iter, callback=callback)

    return tomo
