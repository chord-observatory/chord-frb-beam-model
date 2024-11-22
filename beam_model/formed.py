"""
Provides a description of the synthesized CHORD beams.

"""
import numpy as np
from scipy import constants as phys_const
from . import BeamModel

_SPEED_OF_LIGHT = phys_const.speed_of_light

class TiedArrayBeamModel(BeamModel):
    """
    A beam model for an arbitrarily pointed beam with shape calculated
    analytically from the angular delays.

    Parameters
    ----------

    config : dict
        A dictionary containing:

        'ew_feed_sep' : E-W separation in meters of feeds.

        'ns_feed_sep' : N-S separation in meters of feeds.

        'Nx' : number of E-W feeds.

        'Ny' : number of N-S feeds.
    """

    def __init__(self, config=None):

        super(TiedArrayBeamModel, self).__init__(config)

        self.ns_feed_sep = self.config["ns_feed_sep"]
        self.ew_feed_sep = self.config["ew_feed_sep"]
        self.Nx = self.config["Nx"]
        self.Ny = self.config["Ny"]

    def get_sensitivity(self, beam_positions, positions, freqs):
        """
        For an array of positions and frequencies give the beam sensitivity.

        Parameters
        ----------

        beam_positions : array_like
             Positions in telescope unit sphere coordinates ``x_tel`` and ``y_tel`` of tied array beam(s)
             in degrees.
             Has shape (N,2).
        positions : array_like
             Positions in telescope unit sphere coordinates ``x_tel`` and ``y_tel``
             where sensitivity will be calcualted in degrees.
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

        x_tel = positions[..., 0]
        y_tel = positions[..., 1]

        freqs = np.atleast_1d(freqs)
        beam_positions = np.atleast_2d(beam_positions)
        beam_positions = np.tile(beam_positions, len(freqs)).reshape(
            len(beam_positions), len(freqs), 2
        )

        offsets_x_tel = beam_positions[:, :, 0]
        offsets_y_tel = beam_positions[:, :, 1]

        x_sens = _get_beam_shape_analytic(
            x_tel, freqs, offsets_x_tel, self.ew_feed_sep, self.Nx
        )
        y_sens = _get_beam_shape_analytic(
            y_tel, freqs, offsets_y_tel, self.ns_feed_sep, self.Ny
        )
        return x_sens * y_sens




def _beam_fwhm(N, feed_sep, freq):
    """
    Calculate FWHM of synthesized beam for a given frequnecy

    Parameters
    ----------

    freq : float
        Frequency in MHz

    Returns
    -------

    float
        FWHM in degrees

    Note
    ----

    The FWHM of the beam pattern for an FFT telescope of side D is
    equivalent to a disk with diameter D/0.87.

    See Tegmark & Zaldarriaga (2009) Phys. Rev. D. 79, 083530

    """

    airy_diameter = (N - 1) * feed_sep / 0.87

    wavelength = _SPEED_OF_LIGHT / (np.array(freq) * 1.0e6)
    return 180.0 / np.pi * np.arcsin(wavelength / airy_diameter)


def _get_beam_shape_analytic(x_tel, freq, offset, feed_sep, N):
    """
    Return the relative power beam (i.e. peak = 1.0) given a telescope
    coordinate (in the unit-spehere cartesian system)
    ``x_tel`` and a frequency, ``freq``.

    Parameters
    ----------

    x_tel : float or array_like
        Telescope coordinate or array of coordinates. Has length N.
    freq : array_like
        Array of frequencies in MHz. Has length M.
    offset : array_like
        Array of beam offsets in telescope coordinates per frequency
        in ``freq``. Has shape K*M.

    Returns
    -------

    N*K*M array of beam sensitivities for each ``x_tel``, ``freq``, ``offset``

    """

    # Implement Equation 36 from 1710.08591.
    sep_in_wavelengths = feed_sep * freq * 1e6 / _SPEED_OF_LIGHT

    sin_arg = offset[None, :, :] - x_tel[..., None, None]
    sin_arg = sin_arg * np.pi * sep_in_wavelengths
    sin_fact = np.sin(sin_arg)
    sin_Nfact = np.sin(N * sin_arg)
    # Take care of limit sin_arg -> n * pi
    tol = 1e-6 / N
    take_lim = np.abs(sin_fact) < tol
    sin_fact[take_lim] = 1
    sin_Nfact[take_lim] = N
    return (sin_Nfact / sin_fact) ** 2 / N**2
