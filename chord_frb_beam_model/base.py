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
        Given a list of beam_ids return the ``[x, y]`` positions of those beams.

        Parameters
        ----------

        beam_ids : array_like
            An array of beam_ids of length N.

        Returns
        -------

        ndarray
            An array of positions for each beam_id, has shape (N,2)
        """

        raise NotImplementedError(
            "get_beam_positions should be implemented in sub-class"
        )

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
        raise NotImplementedError("get_sensitivity should be implemented in sub-class")


    def get_beam_widths(self, beams, freq):
        """
        For a list of beam IDs return the N/S and E/W beam widths.

        Parameters
        ----------

        beams : array_like
             IDs for the beams for which to calculate sensitivities.
             Has shape (N).
        freqs: float or array_like
             Frequency(ies) in MHz.
             Has shape (K).

        Returns
        -------

        ndarray
            Beam width in ``x'' (E/W) and ``y'' (N/S) for each beam and frequency.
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
