"""
Useful functions for calculating things that are independent of what beam
model is being used.
"""

import numpy as np
from datetime import datetime
from scipy.spatial.transform import Rotation
import ephem

from . import config as _config


def get_great_circle_distance(long1, long2, lat1, lat2):
    """
    For a longitude (e.g. RA) and latitude (e.g. dec) in a spherical coordinate
    system, calculate the great circle distance between two points in degrees.
    """

    long1_rad = np.deg2rad(long1)
    long2_rad = np.deg2rad(long2)
    lat1_rad = np.deg2rad(lat1)
    lat2_rad = np.deg2rad(lat2)

    return np.rad2deg(
        np.arccos(
            np.sin(lat1_rad) * np.sin(lat2_rad)
            + np.cos(lat1_rad) * np.cos(lat2_rad) * np.cos(long1_rad - long2_rad)
        )
    )



def _make_observer(config):
    """Return a new ephem.Observer at the site given in a config dict."""
    observer = ephem.Observer()
    observer.lat = np.deg2rad(config["latitude_deg"])
    observer.long = np.deg2rad(config["longitude_deg"])
    return observer


def get_equatorial_from_cartesian(
    x_tel, y_tel, time, telescope_rotation_angle=False, config=None
):
    """
    For x, y cartestian unitsphere coordinates return the RA and Dec

    Parameters
    ----------

    x : float or iterable
         ``x`` position in coordinate grid.
    y : float or iterable
         ``y`` position in coordinate grid.
    time : float or datetime object or astropy.Time object
         Time in UTC. If float, it is considered unix time. 
         NOTE: The time of the datatime object must in UTC, as the timezone is not carried through. For example, supplying a datatime object with
         2pm PT results in a different result than a datetime object with 10pm UTC, even though they are equivalent times. 
    telescope_rotation_angle : float
         Rotation of the coordinate system with respect the telescope axis (deg).
         If None, uses ``config["telescope_rotation_angle"]``.
    config : dict, optional
         Config dict giving the site (``latitude_deg``, ``longitude_deg``) and
         ``telescope_rotation_angle``. Defaults to ``config.current_config``.

    Returns
    -------

    ra : float or ndarray
         Right ascension in celestial coordinates.
    dec : float or ndarray
         Declination in celestial coordinates.

    Notes
    -----

    In this base class these translations assume the beam grid laid out in
    the beam model sphinx doc. If a beam model uses a different convention
    this function will need to be overridden.
    """

    if config is None:
        config = _config.current_config
    observer = _make_observer(config)
    lat = observer.lat  # radians

    z_tel = np.sqrt(1 - x_tel**2 - y_tel**2)
    phi, theta = _cart2sph(z_tel, x_tel, y_tel)
    theta *= -1.0

    if telescope_rotation_angle is None:
        telescope_rotation_angle = config["telescope_rotation_angle"]

    if telescope_rotation_angle:
        # correct for telescope rotation
        # note: frame has 'z' axis at North horizon, and 'x' axis at zenith
        rot = Rotation.from_euler("x", telescope_rotation_angle, degrees=True)
        phi, theta = _cart2sph(*rot.apply(np.array(_sph2cart(phi, theta)).T).T)

    dec = np.arcsin(
        np.cos(lat) * np.cos(phi) + np.sin(lat) * np.sin(phi) * np.cos(theta)
    )

    cosh = (
        -1.0 * (np.cos(phi) - np.cos(lat) * np.sin(dec)) / (np.sin(lat) * np.cos(dec))
    )
    sinh = np.sin(phi) * np.sin(theta) / np.cos(dec)

    hour_angle = np.arctan2(sinh, cosh)

    if isinstance(time, float):
        time = datetime.utcfromtimestamp(time)
    observer.date = time

    ra_deg = np.rad2deg(observer.sidereal_time() - hour_angle) % 360
    dec_deg = np.rad2deg(dec)

    # precession correction
    try:
        coord_ephem = [
            ephem.Equatorial(
                ephem.Equatorial(np.deg2rad(ra_i), np.deg2rad(dec_i), epoch=time),
                epoch=ephem.J2000,
            )
            for ra_i, dec_i in zip(ra_deg, dec_deg)
        ]
        ra_rad, dec_rad = zip(*[(n.ra, n.dec) for n in coord_ephem])
    except TypeError:
        coord_ephem = ephem.Equatorial(
            ephem.Equatorial(np.deg2rad(ra_deg), np.deg2rad(dec_deg), epoch=time),
            epoch=ephem.J2000,
        )
        ra_rad = coord_ephem.ra
        dec_rad = coord_ephem.dec

    ra_deg = np.rad2deg(ra_rad)
    dec_deg = np.rad2deg(dec_rad)
    return ra_deg, dec_deg

def get_cartesian_from_equatorial(
    ra_deg, dec_deg, time, telescope_rotation_angle=False, degrees=True, config=None,
):
    """
    For RA and Dec coordinates return telescope x, y unit sphere coordinates.

    Parameters
    ----------

    ra_deg : float or iterable
         Right ascension in celestial coordinates in degrees.
    dec_deg : float or iterable
         Declination in celestial coordinates in degrees.
    time : float or datetime object or astropy.Time object
         Time in UTC. If float, it is considered unix time. 
         NOTE: The time of the datatime object must in UTC, as the timezone is not carried through. For example, supplying a datatime object with
         2pm PT results in a different result than a datetime object with 10pm UTC, even though they are equivalent times. 
    telescope_rotation_angle : float
         Rotation of the coordinate system with respect the telescope axis (deg).
         If None, uses ``config["telescope_rotation_angle"]``.
    config : dict, optional
         Config dict giving the site (``latitude_deg``, ``longitude_deg``) and
         ``telescope_rotation_angle``. Defaults to ``config.current_config``.
    degrees : bool
        If True return value in degrees instead of cartesian.

    Returns
    -------

    x : float or ndarray
         ``x`` position in coordinate grid.
    y : float or ndarray
         ``y`` position in coordinate grid.
    """

    if config is None:
        config = _config.current_config
    observer = _make_observer(config)
    lat = observer.lat  # radians

    if isinstance(time, float):
        time = datetime.utcfromtimestamp(time)
    observer.date = time

    # precession correction
    try:
        coord_ephem = [
            ephem.Equatorial(
                ephem.Equatorial(
                    np.deg2rad(ra_i), np.deg2rad(dec_i), epoch=ephem.J2000
                ),
                epoch=time,
            )
            for ra_i, dec_i in zip(ra_deg, dec_deg)
        ]
        ra_rad, dec_rad = zip(*[(n.ra, n.dec) for n in coord_ephem])
    except TypeError:
        coord_ephem = ephem.Equatorial(
            ephem.Equatorial(
                np.deg2rad(ra_deg), np.deg2rad(dec_deg), epoch=ephem.J2000
            ),
            epoch=time,
        )
        ra_rad = coord_ephem.ra
        dec_rad = coord_ephem.dec
    ra_deg = np.rad2deg(ra_rad)
    dec_deg = np.rad2deg(dec_rad)

    hour_angle = (observer.sidereal_time() - np.deg2rad(ra_deg)) % (np.pi * 2.0)
    dec = np.deg2rad(dec_deg)

    phi = np.arccos(
        np.cos(lat) * np.sin(dec) - np.sin(lat) * np.cos(dec) * np.cos(hour_angle)
    )

    sintheta = np.cos(dec) * np.sin(hour_angle) / np.sin(phi)
    costheta = (np.sin(dec) - np.cos(lat) * np.cos(phi)) / (np.sin(lat) * np.sin(phi))

    theta = np.arctan2(sintheta, costheta)

    if telescope_rotation_angle is None:
        telescope_rotation_angle = config["telescope_rotation_angle"]

    if telescope_rotation_angle:
        # correct for telescope rotation
        # note: frame has 'z' axis at North horizon, and 'x' axis at zenith
        rot = Rotation.from_euler("x", -telescope_rotation_angle, degrees=True)
        phi, theta = _cart2sph(*rot.apply(np.array(_sph2cart(phi, theta)).T).T)

    theta *= -1.0
    z_tel, x_tel, y_tel = _sph2cart(phi, theta)

    return x_tel, y_tel


def _sph2cart(phi, theta):
    """
    Converts spherical coordinates to cartesian coordinates.

    Parameters
    ----------
    phi: float
        polar angle in [0, pi)
    theta: float
        azimuthal angle in [0, 2*pi)

    Returns
    -------
    x, y, z: float
        Cartesian coordinates

    """
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    return x, y, z


def _cart2sph(x, y, z):
    """
    Converts cartesian coordinates to spherical coordinates.

    Parameters
    ----------
    x, y, z: float
        coordinates on unit sphere

    Returns
    -------
    phi, theta: float
        polar and azimuthal angles

    """
    phi = np.arccos(z)
    theta = np.arctan2(y, x)
    return phi, theta
