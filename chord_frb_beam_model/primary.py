"""
Provides a description of the CHORD primary beam.

"""
import numpy as np
import scipy.constants as phys_const
from scipy.special import j1, jn_zeros

from . import BeamModel

_SPEED_OF_LIGHT = phys_const.speed_of_light

class PrimaryBeamModel(BeamModel):
    """
    Provides a description of the primary CHIME beam.

    Parameters
    ----------

    config : dict
        A dictionary of any configuration parameters needed in the beam model.
    """
    # any common set-up needed for all beam models should go here.
    pass


class AiryDiskPrimaryBeamModel(PrimaryBeamModel):
    """
    An analytical desciption of the CHORD dish primary beam based on an airy disk.

    Parameters
    ----------

    config : dict
        A dictionary of any configuration parameters needed in the beam model.
    """
    
    def _airy_disk(self,x,y, x_0, y_0, radius):
        """
        From astropy: https://docs.astropy.org/en/stable/_modules/astropy/modeling/functional_models.html#AiryDisk2D
        """
    
        rz = jn_zeros(1, 1)[0] / np.pi
        r = np.sqrt((x - x_0) ** 2 + (y - y_0) ** 2)[...,np.newaxis] / (radius / rz)

        z = np.ones(r.shape)
        rt = np.pi * r[r > 0]
        z[r > 0] = (2.0 * j1(rt) / rt) ** 2
    
        return z
    
    
    def get_sensitivity(self, positions, freqs):
        """
        Return the sensitivites for a list of positions.

        Parameters
        ----------

        positions : array_like
             Positions in ``x`` and ``y`` coordinates in degrees.
             Has shape (M,2).
        freqs: array_like
             Frequencies in MHz.
             Has shape (K).

        Returns
        -------

        ndarray
            Relative sensitivities for each beam and position. The on-axis
            sensitivity is 1. Has shape (M,K).
        """

        x = positions[..., 0]
        y = positions[..., 1]
        
        airy_first_null = jn_zeros(1, 1)[0] / np.pi
        dish_diameter = self.config["dish_diameter"]
        
        # want radius in radians since x,y in telescope coords
        beam_radius = airy_first_null * _SPEED_OF_LIGHT / dish_diameter /(freqs*1e6)
    
        sensitivities = self._airy_disk(x,y,0,0,beam_radius)
        
        return sensitivities

