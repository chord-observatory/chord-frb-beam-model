from .formed import (
    TiedArrayBeamModel,
)
from .primary import (
    AiryDiskPrimaryBeamModel
)

import numpy as np


class _BaseCompositeMixin:
    """Base class for Mixins that add a primary beam model to a formed beam model."""

    def get_sensitivity(self, beams, positions, freqs):
        """
        For a list of beams return the sensitivities for a list of positions.

        The tied-array (formed) sensitivity multiplied by the primary beam.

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
        freqs = np.atleast_1d(freqs)
        formed_sensitivity = super().get_sensitivity(beams, positions, freqs)
        primary_sensitivity = self.primary_bm.get_sensitivity(positions, freqs)

        return np.moveaxis(
            primary_sensitivity[..., np.newaxis]
            * np.moveaxis(formed_sensitivity, 1, 2),
            2,
            1,
        )


class _AiryDiskPrimaryMixin(_BaseCompositeMixin):
    def __init__(self, config=None):

        super().__init__(config)

        self.primary_bm = AiryDiskPrimaryBeamModel(self.config)


class CHORDCompositeBeamModel(_AiryDiskPrimaryMixin, TiedArrayBeamModel):
    """
    Beam model for CHORD combining the tied-array beam response with the
    dish primary beam. Both are analytic and fast to evaluate.

    Uses `formed.TiedArrayBeamModel` for the tied-array beam and
    `primary.AiryDiskPrimaryBeamModel` for the primary beam. The sensitivity
    is the product of the two.

    Beam and sky positions are given in telescope unit-sphere coordinates
    (``x_tel``, ``y_tel``; direction cosines), not degrees.

    Parameters
    ----------

    config : dict, optional
        Defaults to `config.current_config`. A dictionary containing:

        'Nx' : number of E-W feeds.

        'Ny' : number of N-S feeds.

        'ew_feed_sep' : E-W separation of feeds in meters.

        'ns_feed_sep' : N-S separation of feeds in meters.

        'dish_diameter' : dish diameter in meters.
    """

