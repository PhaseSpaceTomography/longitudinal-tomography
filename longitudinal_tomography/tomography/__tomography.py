"""Module containing the Tomography super class

:Author(s): **Christoffer Hjertø Grindheim**, **Anton Lu**
"""
from __future__ import annotations
import logging

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

import longitudinal_tomography.utils.tomo_config as conf
from .. import exceptions as expt
from ..cpp_routines import libtomo

if TYPE_CHECKING:
    from typing import Callable, Sequence

    from numpy.typing import NDArray as NPArray

log = logging.getLogger(__name__)


class TomographyABC(ABC):
    """Base class for tomography classes.

    This class holds tomography utilities and assertions.

    Parameters
    ----------
    waterfall: ndarray
        2D array of measured profiles, shaped: (nprofiles, nbins).
    x_coords: ndarray: int
        x-coordinates of particles, given as coordinates of the reconstructed
        phase space coordinate system. Shape: (nparts, nprofiles).

    Attributes
    ----------
    nparts: int
        Number of test particles.
    nprofs: int
        Number of profiles (time frames).
    nbins: int
        Number of bins in each profile.
    waterfall: ndarray
        2D array of measured profiles, shaped: (nprofiles, nbins).
        Negative values of waterfall is set to zero, and the waterfall is
        normalized.
    xp: ndarray
        x-coordinates of particles, given as coordinates of the reconstructed
        phase space coordinate system. Shape: (nparts, nprofiles).
    recreated: ndarray
        Recreated waterfall. Directly comparable with
        *Tomography.waterfall*. Shape: (nprofiles, nbins).
    diff: ndarray
        Discrepancy for phase space reconstruction at each iteration
        of the reconstruction process.
    """

    def __init__(self, waterfall: NPArray,
                 x_coords: NPArray | None = None,
                 y_coords: NPArray | None = None):
        waterfall = conf.cast(waterfall)
        self._waterfall = self._normalize_profiles(waterfall.clip(0.0))

        self._nprofs: int = self.waterfall.shape[0]
        self._nbins: int = self.waterfall.shape[1]

        self.xp = x_coords
        self.yp = y_coords

        self.recreated = conf.cast(np.zeros(self.waterfall.shape))
        self.diff: NPArray
        self.diff_split: NPArray
        self.weight: NPArray

    @property
    def waterfall(self) -> NPArray:
        """Waterfall defined as @property.

        Returns
        -------
        waterfall: ndarray
            Measured profiles (nprofiles, nbins).
            waterfall is normalized and its negative values are set to zero.
        """
        return self._waterfall

    @property
    def yp(self) -> NPArray | None:
        """Y-coordinates defined as @property.

        Parameters
        ----------
        value: ndarray, None
            2D array of tracked particles energy coordinates,
            given in phase space coordinates as integers.
            Shape: (nparts, nprofiles).

            By setting tomography.yp = None, the saved y-coordinates
            are deleted.

        Returns
        -------
        xp: ndarray
            particles y-coordinates, given as coordinates of the reconstructed
            phase space coordinate system in integers.
            shape: (nparts, nprofiles).

        Raises
        ------
        CoordinateImportError: Exception
            Provided coordinates are invalid.
        """
        return self._yp

    @yp.setter
    def yp(self, value: NPArray | None):
        if hasattr(value, '__iter__'):
            if self._xp is None:
                raise expt.CoordinateImportError(
                    'The object x-coordinates are None. x-coordinates'
                    'must be provided before the y-coordinates.')

            _yp = conf.cast(value).astype(conf.int32)
            if _yp.shape != self._xp.shape:
                raise expt.CoordinateImportError(
                    'The given y-coordinates should be of the '
                    'same shape as the x-coordinates.')
            else:
                self._yp = _yp

        elif value is None:
            self._yp = None
        else:
            raise expt.CoordinateImportError(
                'Y-coordinates should be iterable, or None.')

    @property
    def xp(self) -> NPArray | None:
        """X-coordinates defined as @property.

        Automatically updates `nparts`.

        Parameters
        ----------
        value: ndarray, None
            2D array of tracked particles phase coordinates,
            given in phase space coordinates as integers.
            Shape: (nparts, nprofiles).

            By setting tomography.xp = None, the saved x-coordinates
            are deleted.

        Returns
        -------
        xp: ndarray
            particles x-coordinates, given as coordinates of the reconstructed
            phase space coordinate system in integers.
            shape: (nparts, nprofiles).

        Raises
        ------
        CoordinateImportError: Exception
            Provided coordinates are invalid.
        XPOutOfImageWidthError: Exception
            Particle(s) out of image width.
        """
        return self._xp

    @xp.setter
    def xp(self, value: NPArray | None):

        if hasattr(value, '__iter__'):
            value = conf.cast(value)

            if value.ndim != 2:
                msg = 'X coordinates have two dimensions ' \
                      '(nparticles, nprofiles)'
                raise expt.CoordinateImportError(msg)

            if not value.shape[1] == self.nprofs:
                msg = f'Imported particles should be ' \
                      f'tracked trough {self.nprofs} profiles. ' \
                      f'Given particles seems so have been tracked trough ' \
                      f'{value.shape[1]} profiles.'
                raise expt.CoordinateImportError(msg)

            if conf.any(value < 0) or conf.any(value >= self.nbins):
                msg = 'X coordinate of particles outside of image width'
                raise expt.XPOutOfImageWidthError(msg)

            self._xp = conf.ascontiguousarray(value, dtype=conf.int32)
            self._nparts = self._xp.shape[0]
            log.info(f'X coordinates of shape {self._xp.shape} loaded.')

        elif value is None:
            self._xp = None
            self._nparts = None
            log.info('X coordinates set to None')

        else:
            msg = 'X coordinates should be iterable, or None.'
            raise expt.CoordinateImportError(msg)

    @property
    def nparts(self) -> int | None:
        """Number of particles defined as @property.

        Returns
        -------
        nparts: int
            Number of test particles.
        """
        return self._nparts

    @property
    def nbins(self) -> int:
        """Number of profile bins defined as @property.

        Returns
        -------
        nbins: int
            Number of bins in each profile.
        """
        return self._nbins

    @property
    def nprofs(self) -> int:
        """Number of profiles defined as @property.

        nprofs: int
            Number of profiles (time frames).
        """
        return self._nprofs

    def _normalize_profiles(self, waterfall: NPArray) -> NPArray:
        if not waterfall.any():
            raise expt.WaterfallReducedToZero()
        waterfall /= conf.sum(waterfall, axis=1)[:, None]
        return waterfall

    # Calculates discrepancy for the whole waterfall
    def _discrepancy(self, diff_waterfall: NPArray) -> float:
        return np.sqrt(
            np.sum(diff_waterfall ** 2) / (self.nbins * self.nprofs))

    # Created xp array modified to point at flattened version of waterfall.
    def _create_flat_points(self) -> NPArray:
        if self.xp is None:
            raise expt.CoordinateError(
                'x-coordinates must be provided.')
        flat_points = self.xp.copy()
        for i in range(self.nprofs):
            flat_points[:, i] += self.nbins * i
        return flat_points

    # Finding the reciprocal of the number of particles in
    # a bin. Done to counterbalance the different amount of
    # particles in the different bins.
    # Bins with fewer particles have a larger amplification,
    # relative to bins containing many particles.
    def _reciprocal_particles(self) -> NPArray:
        if self.xp is None or self.nparts is None:
            raise expt.CoordinateError(
                'x-coordinates must be provided.')
        ppb = np.zeros((self.nbins, self.nprofs))
        ppb = self._count_particles_in_bins(
            ppb, self.nprofs, self.xp, self.nparts)

        # Setting bins with zero particles one to avoid division by zero.
        ppb[ppb == 0] = 1
        return np.max(ppb) / ppb

    def _reciprocal_particles_multi(self,
                                    centers: Sequence[float]) -> NPArray:
        if self.xp is None or self.nparts is None:
            raise expt.CoordinateError(
                'x-coordinates must be provided.')

        ppb = np.zeros((self.nprofs, self.nbins))
        # for c in centers:
        #     ppb = self._count_particles_in_bins(
        #         ppb, self.nprofs, self.xp+int(np.floor(c)), self.nparts)
        ppb = libtomo.count_particles_in_bins_multi(ppb, self.xp.T, centers,
                                                    self.nprofs, self.nparts,
                                                    self.nbins, len(centers))

        # Setting bins with zero particles one to avoid division by zero.
        ppb[ppb == 0] = 1
        return np.max(ppb) / ppb

    # Needed by reciprocal particles function.
    # TODO: removed njit, reimplement in C in the future
    def _count_particles_in_bins(self, ppb: NPArray,
                                 profile_count: int,
                                 xp: NPArray, nparts: int) -> NPArray:

        # ppb = libtomo.count_particles_in_bins(ppb, xp, profile_count, nparts,
        #                                       ppb.shape[0])
        # ppb = libtomo.count_particles_in_bins(ppb, xp, nparts, nbins, profile_count)
        for i in range(profile_count):
            for j in range(nparts):
                ppb[xp[j, i], i] += 1
        return ppb

    @abstractmethod
    def run(self, niter: int = 20, verbose: bool = False,
            callback: Callable[[int, int], None] | None = None) -> NPArray:
        pass
