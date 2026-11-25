"""
Configuration for chord_frb_beam_model

End goal is to read eveything in from constants.py, kotekan configuration,
or some other centralized configuration.
"""
from os import path

data_dir = path.join(path.dirname(path.abspath(__file__)), "data")

pathfinder_config = {
    "Nx": 11,  # int; number of EW feeds
    "Ny": 6,  # int; number of NS feeds
    "ns_feed_sep": 8.5,  # float; NS feed separation in meters
    "ew_feed_sep": 6.3,  # float; EW feed separation in meters
    "dish_diameter": 6.0,  # float; dish diameter in meters
    "telescope_rotation_angle": 0.0,  # float; deg from true north. Update if measured
    "latitude_deg": 49.32,  # float; site latitude. Update with surveyed value
    "longitude_deg": -119.62,  # float; site longitude (east +). Update with surveyed value
    # str; beam positions file in data/ (from Seth), beam 0 at centre, numbered by distance from centre
    "beam_layout": "chord64_coord.npy",
}

full_config = {
    "Nx": 22,  # int; number of EW feeds
    "Ny": 24,  # int; number of NS feeds
    "ns_feed_sep": 8.5,  # float; NS feed separation in meters
    "ew_feed_sep": 6.3,  # float; EW feed separation in meters
    "dish_diameter": 6.0,  # float; dish diameter in meters
    "telescope_rotation_angle": 0.0,  # float; deg from true north. Update if measured
    "latitude_deg": 49.32,  # float; site latitude. Update with surveyed value
    "longitude_deg": -119.62,  # float; site longitude (east +). Update with surveyed value
    # str; beam positions file in data/ (from Seth), beam 0 at centre, numbered by distance from centre
    "beam_layout": "chord_coord.npy",
}

current_config = pathfinder_config

# Define which model to load
current_model_name = "CHORDCompositeBeamModel"

