from .formed import (
    FFTFormedSincNSBeamModel,
    FFTFormedActualBeamModel,
    TiedArrayBeamModel,
)
from .primary import (
    ApproximatePrimaryBeamModel,
    SimulatedPrimaryBeamModel,
    DataDrivenPrimaryBeamModel,
    DataDrivenSVD_v3PrimaryBeamModel,
)

import os.path
import numpy as np


class _BaseCompositeMixin:
    """Base class for Mixins that add a parimary beam model to a formed beam model."""

    def get_sensitivity(self, beams, positions, freqs):
        """
        For a list of beam IDs return the sensitivites for a list of positions.

        Parameters
        ----------

        beams : array_like
             IDs for the beams for which to calculate sensitivities.
             Has shape (N).
        positions : array_like
             Positions in ``x`` and ``y`` coordinates in degrees.
             Has shape (M,2).
             See beam model doc for coordinate description.
        freqs: array_like
             Frequencies in MHz.
             Has shape (K).

        Returns
        -------

        ndarray
            Relative sensitivities for each beam and position. The on-axis
            sensitivity is 1. Has shape (M,N,K).
        """

        formed_sensitivity = super().get_sensitivity(beams, positions, freqs)

        if type(self.primary_bm) != DataDrivenSVD_v3PrimaryBeamModel:
            primary_sensitivity = self.primary_bm.get_sensitivity(positions, freqs)
        else:
            p_sensx, p_sensy = self.primary_bm.get_sensitivity(positions, freqs)
            primary_sensitivity = (p_sensx**2 + p_sensy**2)/2

        return np.moveaxis(
            primary_sensitivity[..., np.newaxis]
            * np.moveaxis(formed_sensitivity, 1, 2),
            2,
            1,
        )


class _ApproximatePrimaryMixin(_BaseCompositeMixin):
    def __init__(self, config=None):

        super().__init__(config)

        primary_config = {}
        self.primary_bm = ApproximatePrimaryBeamModel(primary_config)


class _SimulatedPrimaryMixin(_BaseCompositeMixin):
    def __init__(self, config=None):

        super().__init__(config)

        primary_config = {
            "datapath": os.path.dirname(__file__) + "/bm_data/primary_power_beam.npz",
            "nside": 256,
            "nfreq": 200,
        }
        self.primary_bm = SimulatedPrimaryBeamModel(primary_config)


class _DataDrivenPrimaryMixin(_BaseCompositeMixin):
    def __init__(self, config=None, interpolate_bad_freq=False):

        super().__init__(config)

        primary_params = ["datapath_xpol", "datapath_ypol"]
        primary_config = {k: v for k, v in self.config.items() if k in primary_params}
        self.primary_bm = DataDrivenPrimaryBeamModel(
            primary_config, interpolate_bad_freq
        )


class _DataDrivenSVD_v3PrimaryMixin(_BaseCompositeMixin):
    def __init__(self, config=None):

        super().__init__(config)

        primary_params = ["datapath_SVD_xpol", "datapath_SVD_ypol", "datapath_SVD_v3"]
        primary_config = {k: v for k, v in self.config.items() if k in primary_params}
        self.primary_bm = DataDrivenSVD_v3PrimaryBeamModel(
            primary_config
        )


class CompositeBeamModel(_DataDrivenPrimaryMixin, FFTFormedSincNSBeamModel):
    """
    Beam model that combines reponse from synthesized FFT beams and model
    of primary beam. The models are chosen to be fast to run.

    Uses `formed.FFTFormedSincNSBeamModel` for the formed beam and
    `primary.DataDrivenPrimaryBeamModel` for the primary beam model.

    Formerly FutureCompositeBeamModel

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'beam_sep_x' : separation in degress of E-W beams.

        'feed_sep' : physical N-S separation of feeds in meters.

        'Nx' : number of E-W beam columns.

        'Ny' : number of N-S beam rows.

        'clamp_pad' : Factor that the FFT is padded in beam forming.

        'clamp_tile' : Factor that the FFT is extended beyond Nyquist freq.

        'clamp_freq' : Frequency at which reference angles to clamp to are determined.

        'datapath_xpol' : Path to the .h5 data file for the x polarization

        'datapath_ypol' : Path to the .h5 data file for the y polarization
    """


class CompositeAccurateBeamModel_v3(_DataDrivenSVD_v3PrimaryMixin, FFTFormedActualBeamModel):
    """
    Beam model that combines reponse from synthesized FFT beams and model
    of primary beam. The models are chosen to be fast to run.

    Uses `formed.FFTFormedActualBeamModel` for the formed beam and
    `primary.DataDrivenSVD_v3PrimaryBeamModel` for the primary beam model.

    Formerly FutureCompositeBeamModel in the future.

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'beam_sep_x' : separation in degress of E-W beams.

        'feed_sep' : physical N-S separation of feeds in meters.

        'Nx' : number of E-W beam columns.

        'Ny' : number of N-S beam rows.

        'clamp_pad' : Factor that the FFT is padded in beam forming.

        'clamp_tile' : Factor that the FFT is extended beyond Nyquist freq.

        'clamp_freq' : Frequency at which reference angles to clamp to are determined.

        'datapath_xpol' : Path to the .h5 data file for the x polarization

        'datapath_ypol' : Path to the .h5 data file for the y polarization
    """


class MostAccurateCompositeBeamModel(_SimulatedPrimaryMixin, FFTFormedActualBeamModel):
    """
    Beam model that combines reponse from synthesized FFT beams and model
    of primary beam. The models are chosen to be accurate, but its slow.

    Uses `formed.FFTFormedActualBeamModel` for the formed beam and
    `primary.SimulatedPrimaryBeamModel` for the primary beam model.

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'beam_sep_x' : separation in degress of E-W beams.

        'feed_sep' : physical N-S separation of feeds in meters.

        'Nx' : number of E-W beam columns.

        'Ny' : number of N-S beam rows.

        'clamp_pad' : Factor that the FFT is padded in beam forming.

        'clamp_tile' : Factor that the FFT is extended beyond Nyquist freq.

        'clamp_freq' : Frequency at which reference angles to clamp to are determined.
    """


class FutureCompositeBeamModel(_DataDrivenPrimaryMixin, FFTFormedSincNSBeamModel):
    """
    Beam model that combines reponse from synthesized FFT beams and model
    of primary beam. The models are chosen to be fast to run.

    Uses `formed.FFTFormedSincNSBeamModel` for the formed beam and
    `primary.DataDrivenPrimaryBeamModel` for the primary beam model.

    Is identical to CompositeBeamModel right now.

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'beam_sep_x' : separation in degress of E-W beams.

        'feed_sep' : physical N-S separation of feeds in meters.

        'Nx' : number of E-W beam columns.

        'Ny' : number of N-S beam rows.

        'clamp_pad' : Factor that the FFT is padded in beam forming.

        'clamp_tile' : Factor that the FFT is extended beyond Nyquist freq.

        'clamp_freq' : Frequency at which reference angles to clamp to are determined.

        'datapath_xpol' : Path to the .h5 data file for the x polarization

        'datapath_ypol' : Path to the .h5 data file for the y polarization
    """


class FutureMostAccurateCompositeBeamModel(
    _DataDrivenPrimaryMixin, FFTFormedActualBeamModel
):
    """
    Beam model that combines reponse from synthesized FFT beams and model
    of primary beam. The models are chosen to be accurate, but its slow.

    Uses `formed.FFTFormedActualBeamModel` for the formed beam and
    `primary.DataDrivenPrimaryBeamModel` for the primary beam model.

    Will replace MostAccurateCompositeBeamModeal in the future.

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'beam_sep_x' : separation in degress of E-W beams.

        'feed_sep' : physical N-S separation of feeds in meters.

        'Nx' : number of E-W beam columns.

        'Ny' : number of N-S beam rows.

        'clamp_pad' : Factor that the FFT is padded in beam forming.

        'clamp_tile' : Factor that the FFT is extended beyond Nyquist freq.

        'clamp_freq' : Frequency at which reference angles to clamp to are determined.

        'datapath_xpol' : Path to the .h5 data file for the x polarization

        'datapath_ypol' : Path to the .h5 data file for the y polarization
    """


class TiedArrayCompositeBeamModel(_DataDrivenPrimaryMixin, TiedArrayBeamModel):
    """
    Beam model that combines response from synthesized Tied Array beams (i.e.
    at arbitrary sky locations) and model of primary beam.

    Uses `formed.TiedArrayBeamModel` for the formed beam and
    `primary.DataDrivenPrimaryBeamModel` for the primary beam model.

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'ew_feed_sep' : E-W separation in meters of feeds.

        'ns_feed_sep' : N-S separation in meters of feeds.

        'Nx' : number of E-W feeds.

        'Ny' : number of N-S feeds.

        'datapath_xpol' : Path to the .h5 data file for the x polarization

        'datapath_ypol' : Path to the .h5 data file for the y polarization
    """

    def get_sensitivity(self, beam_positions, positions, freqs):
        """
        For a list of beam IDs return the sensitivites for a list of positions.

        Parameters
        ----------

        beam_positions : array_like
             Positions in ``x`` and ``y`` coordinates of tied array beam(s)
             in degrees.
             Has shape (N,2).
             See beam model doc for coordinate description.
        positions : array_like
             Positions in ``x`` and ``y`` coordinates of where sensitivity
             will be calcualted in degrees.
             Has shape (M,2).
        freqs: array_like
             Frequencies in MHz.
             Has shape (K).

        Returns
        -------

        ndarray
            Relative sensitivities for each beam and position. The on-axis
            sensitivity is 1. Has shape (M,N,K).
        """

        # Use get_senitivity from _DataDrivenPrimaryMixin, this is here just
        # to override docstring and arguments for beams -> beam_positions.
        return super().get_sensitivity(beam_positions, positions, freqs)
