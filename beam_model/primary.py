"""
Provides a description of the CHIME primary beam.

"""
from __future__ import division

from builtins import range
import numpy as np
import ephem
import scipy.constants as phys_const
from healpy.pixelfunc import get_map_size, get_interp_val, pix2ang, ang2pix, npix2nside
from healpy import Rotator
from scipy.interpolate import interp1d, RegularGridInterpolator
import h5py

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

    def get_map_coords_from_position(self, x, y, shift=0.0):
        """
        For a position x, y in the beam grid return the map coords.
        Map coords (lon, lat) are defined such that the map is centered
        at the CHIME meridian but at zero latitude.

        Parameters
        ----------

        x : float
             ``x`` position in coordinate grid.
        y : float
             ``y`` position in coordinate grid.

        Returns
        -------

        lon : float
             Map longitude, degrees
        lat : float
             Map latitude, degrees

        Notes
        -----

        In this base class these translations assume the beam grid laid out in
        the beam model sphinx doc. If a beam model uses a different convention
        this function will need to be overridden.

        """

        lat = self.location.lat + np.deg2rad(shift)  # radians

        # use frame where poles are on horizon to avoid singularity at zenith

        phi = np.pi / 2.0 - np.deg2rad(y)  # polar angle
        theta = np.deg2rad(x) / np.sin(phi)  # azimuthal angle

        dec = np.arcsin(
            np.cos(lat) * np.cos(phi) + np.sin(lat) * np.sin(phi) * np.cos(theta)
        )

        cosh = (
            -1.0
            * (np.cos(phi) - np.cos(lat) * np.sin(dec))
            / (np.sin(lat) * np.cos(dec))
        )
        sinh = np.sin(phi) * np.sin(theta) / np.cos(dec)

        hour_angle = np.arctan2(sinh, cosh)

        ra_deg = (np.rad2deg(-hour_angle)) % 360
        dec_deg = np.rad2deg(dec)

        return ra_deg, dec_deg


class ApproximatePrimaryBeamModel(PrimaryBeamModel):
    """
    This class contains an empirical approximation to the simulated primary
    beam model in `SimulatedPrimaryBeamModel`.

    Parameters:

    config : dict
        A dictionary containing: Nothing right now...

    """

    def _primary_fwhm(self, freq, y):
        """
        Calculate FWHM of primary beam for a given frequnecy and zenith
        angle.

        Parameters
        ----------

        freq : float
            Frequency in MHz

        y : float
            `y` coordinate in deg.

        Returns
        -------

        float
            FWHM in degrees
        """

        effective_diameter = 14.7 * np.cos(np.deg2rad(y)) ** 0.5
        wavelength = _SPEED_OF_LIGHT / (np.array(freq) * 1.0e6)

        return np.rad2deg(np.arcsin(wavelength[..., np.newaxis] / effective_diameter)).T

    def get_sensitivity(self, positions, freqs):
        """
        Return the sensitivites for a list of positions.

        Parameters
        ----------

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
            sensitivity is 1. Has shape (M,K).

        TODO: put hardcoded numbers into config
        """

        x = positions[..., 0]
        y = positions[..., 1]

        primary_fwhm = self._primary_fwhm(freqs, y)

        x_sensitivity_gaussian = np.exp(-0.5 * x**2 / (0.42 * primary_fwhm.T) ** 2).T
        y_sensitivity_drop_off = np.cos(np.deg2rad(y)) ** 4

        return y_sensitivity_drop_off[..., np.newaxis] * x_sensitivity_gaussian


class DataDrivenSVDPrimaryBeamModel(PrimaryBeamModel):
    """
    This class loads and interpolates the data driven primary beam model from 
    CHIME/cosmo curated by Saurabh. It is based on a coupling model applied 
    to holography data. This is the newer version (2021) of the other data driven
    primary beam model.

    Parameters:

    config : dict
        A dictionary containing: 'datapath_xpol', 'datapath_ypol', 'datapath_xpol_diff', and 'datapath_ypol_diff'
            'datapath_SVD_xpol' : Path to the .h5 data file for the x polarization
            'datapath_SVD_ypol' : Path to the .h5 data file for the y polarization
            'datapath_xpol_resid' : Path to the .h5 data file for the x polarization errors (optional)
            'datapath_ypol_resid' : Path to the .h5 data file for the y polarization errors (optional)

    """

    def __init__(self, config, interpolate_bad_freq=False):

        super(DataDrivenSVDPrimaryBeamModel, self).__init__(config)

        datafile_xpol = h5py.File(config["datapath_SVD_xpol"], "r") #dimensions: nfrequency, ny, nx
        datafile_ypol = h5py.File(config["datapath_SVD_ypol"], "r") #dimensions: nfrequency, ny, nx
        
        beam_XX = datafile_xpol['voltage_beam'][:]
        beam_YY = datafile_ypol['voltage_beam'][:]
        
        index_map_xpol = datafile_xpol["index_map"]
        index_map_ypol = datafile_ypol["index_map"]
        
        # Keep the polarizations separate because we see best results this way
        self.beam_map_interpolator_y = RegularGridInterpolator(
            (
                index_map_ypol['frequency'][:], 
                index_map_ypol['tel_y'][:], 
                index_map_ypol['tel_x'][:]
            ), 
            beam_YY, 
            bounds_error=False, 
            fill_value=np.nan
        )

        self.beam_map_interpolator_x = RegularGridInterpolator(
            (
                index_map_xpol['frequency'][:], 
                index_map_xpol['tel_y'][:], 
                index_map_xpol['tel_x'][:]
            ), 
            beam_XX,               
            bounds_error=False, 
            fill_value=np.nan)
        
        if 'datapath_xpol_resid' in config.keys():
            
            datafile_xpol_diff = h5py.File(config["datapath_xpol_resid"], "r")
            resid_XX = datafile_xpol_diff["beam_residuals_2D"][:]
            
            self.bm_error_interpolator_x = RegularGridInterpolator(
            (
                index_map_xpol['frequency'][:], 
                index_map_xpol['tel_y'][:], 
                index_map_xpol['tel_x'][:]
            ), 
            resid_XX,               
            bounds_error=False, 
            fill_value=np.nan)
            
        if 'datapath_ypol_resid' in config.keys():
            
            datafile_ypol_diff = h5py.File(config["datapath_ypol_resid"], "r")
            resid_YY = datafile_ypol_diff["beam_residuals_2D"][:]
            
            self.bm_error_interpolator_y = RegularGridInterpolator(
            (
                index_map_ypol['frequency'][:], 
                index_map_ypol['tel_y'][:], 
                index_map_ypol['tel_x'][:]
            ), 
            resid_YY,
            bounds_error=False,
            fill_value=np.nan)

    def get_sensitivity(self, positions, freqs, positions_format="frb"):
        """
        Return the sensitivites for a list of positions and frequencies.
        
        TODO: make this function return NaNs for the frequencies that are not defined in 
        index_map_ypol['frequency'] and index_map_xpol['frequency']
        
        Parameters
        ----------

        positions : array_like
             Positions in ``x`` and ``y`` coordinates in degrees (or cartesian).
             Has shape (M,2).
             See beam model doc for coordinate description.
        freqs: array_like
             Frequencies in MHz.
             Has shape (K).
        positions_format: "frb" or "cartesian"
            The reference format for positions. Input "frb" for FRB-side positions (described by Paul here:
            https://chimefrb.github.io/frb_common/build/html/beam_model.html#coordinate-conventions), 
            and "cartesian" for Cosmology-side coordinates. Uses "frb" by default.

        Returns
        -------

        "sens_y" : ndarray
            Relative sensitivities for each beam and position (y-polarization only). The
            sensitivity is 1 at the position of CygA for all frequencies. 
            Has shape (M,K).
            
        "sens_x" : ndarray
            Relative sensitivities for each beam and position (x-polarization only). The
            sensitivity is 1 at the position of CygA for all frequencies. 
            Has shape (M,K).
            
        "sensitivity" : ndarray
            Relative sensitivities for each beam and position. The
            sensitivity is 1 at the position of CygA for all frequencies. 
            Has shape (M,K).
        """
        
        positions = np.atleast_2d(positions)
        freqs = np.atleast_1d(freqs)

        if positions_format == "frb":
            x_tel, y_tel = self.get_cartesian_from_position(positions[..., 1], positions[..., 0])
        elif positions_format == "cartesian":
            x_tel = -positions[..., 0]
            y_tel = positions[..., 1]
        else: 
            print("The positions format you inputted is not recognized:" + positions_format)
            print("""Try one of:
                    \n    "cartesian"    for cartesian telescope positions (cosmology side)
                    \n    "frb"          for FRB-side positions""")

        grid_points = np.transpose(
            [
                np.tile(freqs, len(positions)),
                np.repeat(x_tel, len(freqs)),
                np.repeat(y_tel, len(freqs)),
            ]
        )

        sens_y = self.beam_map_interpolator_y(grid_points).reshape([len(positions), len(freqs)])#.squeeze()
        sens_x = self.beam_map_interpolator_x(grid_points).reshape([len(positions), len(freqs)])#.squeeze()
        
        # square the beam model response to get sensitivity in power units (instead of voltage)
        sens = {
            "sens_y" : sens_y**2, 
            "sens_x" : sens_x**2,
            "sensitivity" : (sens_y**2 + sens_x**2)/2
        }
        
        return sens
    
    def get_error_on_sensitivity(self, positions, freqs, positions_format="frb"):
        """
        Return the error on the sensitivites for a list of positions and frequencies.

        Parameters
        ----------

        positions : array_like
             Positions in ``x`` and ``y`` coordinates in degrees (or cartesian).
             Has shape (M,2).
             See beam model doc for coordinate description.
        freqs: array_like
             Frequencies in MHz.
             Has shape (K).
        positions_format: "frb" or "cartesian"
            The reference format for positions. Input "frb" for FRB-side positions (described by Paul here:
            https://chimefrb.github.io/frb_common/build/html/beam_model.html#coordinate-conventions), 
            and "cartesian" for Cosmology-side coordinates. Uses "frb" by default.

        Returns
        -------

        "err_y" : ndarray
            Errors on the sensitivities for each position and frequency (y-polarization only).
            Has shape (M,K).
            
        "err_x" : ndarray
            Errors on the sensitivities for each position and frequency (x-polarization only). 
            Has shape (M,K).
            
        "err_bm_x" : ndarray
            Errors on the beam model responses for each position and frequency (x-polarization only). 
            Has shape (M,K). Note: this is the error on the raw beam model response (i.e. on the square
            root of the sensitivity).
            
        "err_bm_y" : ndarray
            Errors on the beam model responses for each position and frequency (x-polarization only). 
            Has shape (M,K). Note: this is the error on the raw beam model response (i.e. on the square
            root of the sensitivity).
            
        """
        
        positions = np.atleast_2d(positions)
        freqs = np.atleast_1d(freqs)

        if positions_format == "frb":
            # TODO: check if x and y are correctly inversed
            x_tel, y_tel = self.get_cartesian_from_position(positions[..., 1], positions[..., 0])
        elif positions_format == "cartesian":
            x_tel = -positions[..., 0]
            y_tel = positions[..., 1]
        else: 
            print("The positions format you inputted is not recognized:" + positions_format)
            print("""Try one of:
                    \n    "cartesian"    for cartesian telescope positions (cosmology side)
                    \n    "frb"     for FRB-side positions""")
            
        grid_points = np.transpose(
            [
                np.tile(freqs, len(positions)),
                np.repeat(x_tel, len(freqs)),
                np.repeat(y_tel, len(freqs)),
            ]
        )
        
        try:
            err_bm_y = self.bm_error_interpolator_y(grid_points).reshape([len(positions), len(freqs)])#.squeeze()
        except AttributeError:
            print("ERROR: Check that you gave the path to the file for the y-polarization errors.")
            err_bm_y = np.nan
        
        try:
            err_bm_x = self.bm_error_interpolator_x(grid_points).reshape([len(positions), len(freqs)])#.squeeze()
        except AttributeError:
            print("ERROR: Check that you gave the path to the file for the x-polarization errors.")
            err_bm_x = np.nan
        
        # Error propagation: sens = bm**2 --> err_sens = abs(2*bm*err_bm)
        
        bm_x = self.beam_map_interpolator_x(grid_points).reshape([len(positions), len(freqs)])
        bm_y = self.beam_map_interpolator_y(grid_points).reshape([len(positions), len(freqs)])
        
        err_sens_y = np.abs(2*bm_y*err_bm_y)
        err_sens_x = np.abs(2*bm_x*err_bm_x)
        
        err = {
            "err_x" : err_sens_x,
            "err_y" : err_sens_y,
            "err_bm_x" : err_bm_x,
            "err_bm_y" : err_bm_y
        }

        return err

    
class DataDrivenSVD_v3PrimaryBeamModel(PrimaryBeamModel):
    """
    This class loads and interpolates the v3 of data driven primary beam model from 
    CHIME/cosmo curated by Seth. It is derived by deconvolving a point source model of the sky. 
    This is the newer version (2023) of the data driven primary beam model.

    Parameters:

    config : dict
        A dictionary containing: 'datapath_xpol', 'datapath_ypol', 'datapath_xpol_diff', and 'datapath_ypol_diff'
            'datapath_SVD_v3' : Path to the .h5 data containing the beam model

    """

    def __init__(self, config):
        super(DataDrivenSVD_v3PrimaryBeamModel, self).__init__(config)
        # Load data and metadata
        datafile = h5py.File(config["datapath_SVD_v3"], "r")
        self.beam = datafile['beam']
        self.coordinates_tel_x = datafile['index_map']['phi'][:]
        self.coordinates_tel_y = datafile['index_map']['theta'][:]
        self.freq = datafile['index_map']['freq']['centre']
        self.config = config
        
    def get_sensitivity(self, positions, freqs, positions_format="frb"):
        """
        Return the sensitivites for a position and a list of frequencies.
        
        Parameters
        ----------

        positions : array_like
             Positions in ``x`` and ``y`` coordinates in degrees (or cartesian).
             Has shape (2).
             See beam model doc for coordinate description.
        freqs: array_like
             Frequencies in MHz.
             Has shape (K).
        positions_format: "frb" or "cartesian"
            The reference format for positions. Input "frb" for FRB-side positions (described by Paul here:
            https://chimefrb.github.io/frb_common/build/html/beam_model.html#coordinate-conventions), 
            and "cartesian" for Cosmology-side coordinates. Uses "frb" by default.

        Returns
        -------

        "sensitivity" : ndarray
            Relative sensitivities for each beam and position. The
            sensitivity is 1 at the position of CygA for all frequencies. 
            Has shape (M,K).
        """
        
        positions = np.atleast_1d(positions)
        assert positions.size == 2, "Only one position can be given."
        freqs = np.atleast_1d(freqs)

        # Convert position to unit sphere
        if positions_format == "frb":
            x_tel, y_tel = self.get_cartesian_from_position(positions[..., 0], positions[..., 1])
        elif positions_format == "cartesian":
            x_tel = -positions[..., 0]
            y_tel = positions[..., 1]
        else: 
            print(f"The positions format you inputted is not recognized: {positions_format}")
            print("""Try one of:
                    \n    "cartesian"    for cartesian telescope positions (cosmology side)
                    \n    "frb"          for FRB-side positions""")
        
        # Select the 5 points of the model closest to the position for the interpolation
        # Necessary due to the large size of the model
        idx_x = np.argsort(np.abs(self.coordinates_tel_x - x_tel))[:5]
        idx_y = np.argsort(np.abs(self.coordinates_tel_y - y_tel))[:5]
        
        # Load the model around the position
        with h5py.File(self.config["datapath_SVD_v3"], "r") as datafile:
            # The model has shape (freq, pol, input, y, x)
            # pol is (XX, XY, YX, YY); input has len=1
            beam_XX = self.beam[:, 0, 0, idx_y.min() : idx_y.max(), idx_x.min() : idx_x.max()].real
            beam_YY = self.beam[:, 3, 0, idx_y.min() : idx_y.max(), idx_x.min() : idx_x.max()].real
            
        # Interpolate the two polarizations and transpose for output
        beam_map_interpolator_y = RegularGridInterpolator(
            (
                self.freq, 
                self.coordinates_tel_y[idx_y.min() : idx_y.max()], 
                self.coordinates_tel_x[idx_x.min() : idx_x.max()]
            ), 
            beam_YY, 
            bounds_error=True,
        )
        beam_map_interpolator_x = RegularGridInterpolator(
            (
                self.freq, 
                self.coordinates_tel_y[idx_y.min() : idx_y.max()], 
                self.coordinates_tel_x[idx_x.min() : idx_x.max()]
            ),
            beam_XX,               
            bounds_error=True,
        )
        grid_points = np.transpose(
            [
                freqs,
                np.repeat(y_tel, len(freqs)),
                np.repeat(x_tel, len(freqs)),
            ]
        )
        sens_y = beam_map_interpolator_y(grid_points)
        sens_x = beam_map_interpolator_x(grid_points)
        return sens_x, sens_y
    
        
class DataDrivenPrimaryBeamModel(PrimaryBeamModel):
    """
    This class loads and interpolates the data driven primary beam model from
    CHIME/cosmo curated by Saurabh. It is based on a coupling model applied
    to holography data.

    Parameters:

    config : dict
        A dictionary containing: 'datapath_xpol', 'datapath_ypol'
            'datapath_xpol' : Path to the .h5 data file for the x polarization
            'datapath_ypol' : Path to the .h5 data file for the y polarization

    """

    def __init__(self, config, interpolate_bad_freq=False):

        super(DataDrivenPrimaryBeamModel, self).__init__(config)

        datafile_xpol = h5py.File(config["datapath_xpol"], "r")
        datafile_ypol = h5py.File(config["datapath_ypol"], "r")

        index_map_xpol = datafile_xpol["index_map"]
        index_map_ypol = datafile_ypol["index_map"]

        assert (
            np.all(index_map_xpol["x"][:] == index_map_ypol["x"][:])
            and np.all(index_map_xpol["y"][:] == index_map_ypol["y"][:])
            and np.all(index_map_xpol["frequency"][:] == index_map_ypol["frequency"][:])
        )

        bad_freq_xpol = self._get_bad_freq_mask(
            datafile_xpol, include_nans=interpolate_bad_freq
        )
        bad_freq_ypol = self._get_bad_freq_mask(
            datafile_ypol, include_nans=interpolate_bad_freq
        )

        good_freq = np.logical_not(np.logical_or(bad_freq_xpol, bad_freq_ypol))

        total_power_beam = (
            datafile_xpol["voltage_beam_amp"][:] ** 2
            + datafile_ypol["voltage_beam_amp"][:] ** 2
        ) / 2.0  # divide by npol so that max power is 1

        # Is linear inpterpolation enough, should we use splines?
        # (Linear would be more well-behaved, splines potentially smoother).
        # Or could get a higher resolution map from Saurabh
        self.beam_map_interpolator = RegularGridInterpolator(
            (
                index_map_xpol["frequency"][good_freq][
                    ::-1
                ],  # reverse so freq increasing
                index_map_xpol["x"][:],
                index_map_xpol["y"][:],
            ),
            total_power_beam[good_freq][::-1],  # reverse so freq increasing
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

    def _get_bad_freq_mask(self, datafile, tolerance=0.05, include_nans=False):
        """
        Return a boolean array of bad frequecies to be masked in the beam
        map.

        The frequencies are "bad" if the response of CygA deviates more than
        a the fractional tolerance from 1.0.
        """
        cyga_siny = -0.15334373

        cyga_y_ind = np.argmin(np.abs(datafile["index_map"]["y"][:] - cyga_siny))
        meridian_x_ind = np.argmin(np.abs(datafile["index_map"]["x"][:] - 0.0))
        cyga_response = datafile["voltage_beam_amp"][
            :, meridian_x_ind, cyga_y_ind
        ].copy()
        nans = np.isnan(cyga_response)
        if include_nans:
            cyga_response[nans] = 0
        else:
            cyga_response[nans] = 1
        bad_freq = abs(cyga_response - 1) > tolerance

        return bad_freq

    def get_sensitivity(self, positions, freqs):
        """
        Return the sensitivites for a list of positions.

        Parameters
        ----------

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
            Relative sensitivities for each beam and position. The
            sensitivity is 1 at the position of CygA for all frequencies.
            Has shape (M,K).
        """

        positions = np.atleast_2d(positions)
        x = positions[..., 0]
        y = positions[..., 1]

        x_tel, y_tel = self.get_cartesian_from_position(x, y)

        freqs = np.atleast_1d(freqs)

        grid_points = np.transpose(
            [
                np.tile(freqs, len(positions)),
                np.repeat(x_tel, len(freqs)),
                np.repeat(y_tel, len(freqs)),
            ]
        )

        sens = self.beam_map_interpolator(grid_points)

        return sens.reshape([len(positions), len(freqs)])


class SimulatedPrimaryBeamModel(PrimaryBeamModel):
    """
    This class loads a simulated beam model data file from disk.
    Currently this is based on Meiling Deng's simulations but eventually
    we'll use a hybrid simulation+measurement based model.

    Parameters:

    config : dict
        A dictionary containing: 'datapath', 'nside', 'nfreq'
            'datapath' : Path to the .npz data file
            'nside' :  the healpix nside parameter for pixellation.
                It is assumed that the pixel numbering is in RING mode.
            'nfreq' : number of channels the 400-800 MHz band is split into.

    The .npz file at datapath is assumed to have a float array labeled 'data' of size (nfreq, npix)
    where npix is the number of pixels based on the nside parameter as returned by
    healpy.pixelfunc.get_map_size(nside)
    """

    def __init__(self, config):

        super(SimulatedPrimaryBeamModel, self).__init__(config)

        self.nside = config["nside"]
        self.npix = get_map_size(config)  # uses the 'nside' parameter in config
        self.nfreq = config["nfreq"]
        self.frequencies = np.linspace(400.0, 800.0, self.nfreq)

        # remove this hardcoded thing later!
        self.location = ephem.Observer()
        self.location.lat = np.deg2rad(49.3208)
        self.location.long = np.deg2rad(-119.6193)

        datafile = np.load(config["datapath"])

        self.data = datafile["data"]

        assert self.data.shape == (
            self.nfreq,
            self.npix,
        ), "Map size {} does not match expected size {}".format(
            self.data.shape, (self.nfreq, self.npix)
        )

        self.is_pathfinder_map = True
        if self.is_pathfinder_map:
            self.data = self._change_coord(self.data)

    def get_sensitivity(self, positions, freqs):
        """
        Return the sensitivites for a list of positions.

        Parameters
        ----------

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
            sensitivity is 1. Has shape (M,K).
        """

        # see https://chimefrb.github.io/frb_docs/beam_model.html#beam-model-doc-page
        # for definitions of x, y
        x = positions[..., 0]
        y = positions[..., 1]

        # we need to convert these to lon-lat on sky as per the
        shift = -49.3048 if self.is_pathfinder_map else 0
        ra, dec = self.get_map_coords_from_position(x, y, shift=shift)

        npositions = x.ravel().shape[0]
        interpolation_data = np.zeros((self.nfreq, npositions))

        for count in range(self.nfreq):
            interpolation_data[count, :] = get_interp_val(
                self.data[count, :], ra, dec, lonlat=True
            )

        interp_function = interp1d(self.frequencies, interpolation_data, axis=0)

        return interp_function(freqs).T

    def _change_coord(self, m, rotangles=(-2.31574816161, -49.3208, -3.03882783882)):
        npix = m.shape[-1]
        nside = npix2nside(npix)
        ang = pix2ang(nside, np.arange(npix))
        new_ang = Rotator(rotangles)(*ang)
        new_pix = ang2pix(nside, *new_ang)
        return m[..., new_pix]
