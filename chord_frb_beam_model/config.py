"""
Configuration for chord_frb_beam_model

End goal is to read eveything in from constants.py, kotekan configuration,
or some other centralized configuration.
"""
import numpy as np
import ephem
from os import path


data_path = path.abspath(path.join(path.abspath(path.dirname(__file__)), "bm_data/"))

pathfinder_config = {
    "Nx": 11,  # int; number of EW beams
    "Ny": 6,  # int; number of NS beams
    "ns_feed_sep": 8.5,  # float; Physical feed separation in meters
    "ew_feed_sep": 6.3,  # float; Physical feed separation in meters
    "telescope_rotation_angle": 0.0,  # float; deg from true north. Update if measured
    "latitude_deg": 49.32,  # float; site latitude. Update with surveyed value
    "longitude_deg": -119.62,  # float; site longitude (east +). Update with surveyed value
}

full_config = {
    "Nx": 22,  # int; number of EW beams
    "Ny": 24,  # int; number of NS beams
    "ns_feed_sep": 8.5,  # float; Physical feed separation in meters
    "ew_feed_sep": 6.3,  # float; Physical feed separation in meters
    "telescope_rotation_angle": 0.0,  # float; deg from true north. Update if measured
    "latitude_deg": 49.32,  # float; site latitude. Update with surveyed value
    "longitude_deg": -119.62,  # float; site longitude (east +). Update with surveyed value
}

current_config = pathfinder_config

# Define which model to load
current_model_name = "CHORDCompositeBeamModel"

# set up ephem
def _make_observer(cfg):
    """Return an ephem.Observer at the site given in a config dict."""
    observer = ephem.Observer()
    observer.lat = np.deg2rad(cfg["latitude_deg"])
    observer.long = np.deg2rad(cfg["longitude_deg"])
    return observer


for _cfg in (pathfinder_config, full_config):
    _cfg["location"] = _make_observer(_cfg)
