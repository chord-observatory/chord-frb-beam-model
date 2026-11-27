"""
Provides a description of the synthesized CHORD beams.

"""
import numpy as np
from scipy import constants as phys_const
from scipy.optimize import brentq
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

    def get_sensitivity(self, beams, positions, freqs):
        """
        For a list of beams return the sensitivities for a list of positions.

        Parameters
        ----------

        beams : array_like
             Either beam numbers (integer array of shape (N)) or beam
             positions in telescope unit-sphere coordinates (``x_tel``,
             ``y_tel``; float array of shape (N,2)).
        positions : array_like
             Sky positions in telescope unit-sphere coordinates (``x_tel``,
             ``y_tel``) at which to evaluate the sensitivity.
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

        positions = np.asarray(positions, dtype=float)
        x_tel = positions[..., 0]
        y_tel = positions[..., 1]

        freqs = np.atleast_1d(freqs)
        beam_positions = self._resolve_beams(beams)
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

    def get_beam_widths(self, beams, freqs):
        """
        Return the E/W and N/S beam widths (FWHM) for a list of beams.

        In unit-sphere coordinates the tied-array beam shape does not depend
        on pointing, so all beams have the same width at a given frequency.

        Parameters
        ----------

        beams : array_like
             Beam numbers (shape (N)) or beam positions (shape (N,2)); see
             `get_sensitivity`.
        freqs: float or array_like
             Frequency(ies) in MHz.
             Has shape (K).

        Returns
        -------

        ndarray
            FWHM in ``x_tel`` (E/W) and ``y_tel`` (N/S), in unit-sphere
            (direction cosine) units, for each beam and frequency.
            Has shape (N,K,2).
        """
        n_beams = len(self._resolve_beams(beams))
        freqs = np.atleast_1d(freqs)
        widths = np.stack(
            [
                _beam_fwhm(self.Nx, self.ew_feed_sep, freqs),
                _beam_fwhm(self.Ny, self.ns_feed_sep, freqs),
            ],
            axis=-1,
        )
        return np.broadcast_to(widths, (n_beams, len(freqs), 2)).copy()


def _beam_fwhm(N, feed_sep, freq):
    """
    Calculate the FWHM of the tied-array beam along one array axis.

    Solves for the half-power point of the pattern used in
    `_get_beam_shape_analytic`, (sin(N pi t) / (N sin(pi t)))**2 with
    t = feed_sep * u / wavelength, so the result is exact for this model.

    Parameters
    ----------

    N : int
        Number of feeds along the axis.
    feed_sep : float
        Feed separation along the axis in meters.
    freq : float or array_like
        Frequency(ies) in MHz.

    Returns
    -------

    float or ndarray
        FWHM in unit-sphere (direction cosine) units.
    """
    if N < 2:
        raise ValueError("FWHM is undefined for fewer than 2 feeds")

    def _half_power(t):
        return (np.sin(N * np.pi * t) / (N * np.sin(np.pi * t))) ** 2 - 0.5

    t_half = brentq(_half_power, 1e-12, 1.0 / N)
    wavelength = _SPEED_OF_LIGHT / (np.asarray(freq) * 1.0e6)
    return 2.0 * t_half * wavelength / feed_sep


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
