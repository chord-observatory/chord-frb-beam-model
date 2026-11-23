"""
Configuration for chord_frb_beam_model

End goal is to read eveything in from constants.py, kotekan configuration,
or some other centralized configuration.
"""
import numpy as np
import ephem
from os import path

import chime_frb_constants as constants # replace with some sort of CHORD constants?


data_path = path.abspath(path.join(path.abspath(path.dirname(__file__)), "bm_data/"))

pathfinder_config = {
    "Nx": 11,  # int; number of EW beams
    "Ny": 6,  # int; number of NS beams
    "ns_feed_sep": 8.5,  # float; Physical feed separation in meters
    "ew_feed_sep": 6.3,  # float; Physical feed separation in meters
}

full_config = {
    "Nx": 22,  # int; number of EW beams
    "Ny": 24,  # int; number of NS beams
    "ns_feed_sep": 8.5,  # float; Physical feed separation in meters
    "ew_feed_sep": 6.3,  # float; Physical feed separation in meters
}

current_config = pathfinder_config

# Define which model to load
current_model_name = "CHORDCompositeBeamModel"

# set up ephem
chime = ephem.Observer()
chime.lat = np.deg2rad(constants.CHIME_LATITUDE_DEG)
chime.long = np.deg2rad(constants.CHIME_LONGITUDE_DEG)

current_config.update({"location": chime})