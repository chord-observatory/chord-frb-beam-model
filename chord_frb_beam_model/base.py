"""
Base class for models decsribing CHORD beams.

Example
-------

To load beam model as per the current pipeline confiuration:

```
import chord_frb_beam_model
beammod = chord_frb_beam_model.current_model_class(chord_frb_beam_model.current_config)
```

Then do things with `beammod` to your hearts content.

"""
from __future__ import division

from builtins import object
from os import path
import numpy as np
from scipy import constants as phys_const
from . import utils
from .config import current_config, data_dir

_SPEED_OF_LIGHT = phys_const.speed_of_light


class BeamModel(object):
    """
    Provides a description of the synthesized beams.

    Parameters
    ----------

    config : dict
        A dictionary of any configuration parameters needed in the beam model.
        If it has a ``beam_layout`` entry (a file name in the package ``data/``
        directory, a path to a ``.npy`` file, or an (N, 2) array), the beam
        positions are loaded into ``self.beam_positions``.

    Attributes
    ----------

    beam_positions : ndarray or None
        Beam positions in telescope unit-sphere coordinates (``x_tel``,
        ``y_tel``), shape (N, 2). Row index is the beam number. None if the
        config has no ``beam_layout``.
    """

    def __init__(self, config=None):
        if config is None:
            config = current_config
        self.config = config

        layout = config.get("beam_layout")
        if isinstance(layout, str):
            layout = np.load(path.join(data_dir, layout))
        self.beam_positions = None if layout is None else np.asarray(layout)

    def get_beam_positions(self, beam_ids):
        """
        Return the positions of beams given their beam numbers.

        Parameters
        ----------

        beam_ids : int or array_like of int
            Beam numbers (row indices into the config's ``beam_layout``).
            Has shape (N).

        Returns
        -------

        ndarray
            Beam positions in telescope unit-sphere coordinates (``x_tel``,
            ``y_tel``). Has shape (N,2).
        """
        if self.beam_positions is None:
            raise ValueError("config has no 'beam_layout'; beam numbers are undefined")
        beam_ids = np.atleast_1d(beam_ids)
        if not np.issubdtype(beam_ids.dtype, np.integer):
            raise TypeError("beam_ids must be integers")
        n_beams = len(self.beam_positions)
        if np.any((beam_ids < 0) | (beam_ids >= n_beams)):
            raise ValueError(
                "beam_ids must be in the range [0, {}) for this layout".format(n_beams)
            )
        return self.beam_positions[beam_ids]

    def _resolve_beams(self, beams):
        """Return (N,2) beam positions from beam numbers (int) or positions (float)."""
        beams = np.asarray(beams)
        if np.issubdtype(beams.dtype, np.integer):
            return self.get_beam_positions(beams)
        return np.atleast_2d(beams)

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
        raise NotImplementedError("get_sensitivity should be implemented in sub-class")

    def get_beam_widths(self, beams, freqs):
        """
        Return the E/W and N/S beam widths (FWHM) for a list of beams.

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
        raise NotImplementedError("get_beam_widths should be implemented in sub-class")

    def get_equatorial_from_cartesian(self, x_tel, y_tel, time, **kwargs):
        """See `utils.get_equatorial_from_cartesian`."""
        return utils.get_equatorial_from_cartesian(
            x_tel, y_tel, time, config=self.config, **kwargs
        )

    def get_cartesian_from_equatorial(self, ra_deg, dec_deg, time, **kwargs):
        """See `utils.get_cartesian_from_equatorial`."""
        return utils.get_cartesian_from_equatorial(
            ra_deg, dec_deg, time, config=self.config, **kwargs
        )
