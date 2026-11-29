# CHORD FRB Beam Model

Analytic models of the CHORD primary (dish) and tied-array (formed) beams, for
offline simulations and analysis. Derived from the
[CHIME/FRB beam model](https://github.com/chime-frb-open-data/chime-frb-beam-model).

## Installation

```
pip install git+https://github.com/chord-observatory/chord-frb-beam-model.git
```

For development, clone the repository and run `poetry install`.

## Quick start

```python
import numpy as np
from datetime import datetime, timezone
from chord_frb_beam_model import CHORDCompositeBeamModel, config

bm = CHORDCompositeBeamModel(config.full_config)  # default: pathfinder_config

beams = [0, 1, 2]                                 # beam numbers
positions = np.array([[0.0, 0.0], [0.01, -0.02]]) # sky positions (x_tel, y_tel)
freqs = np.array([400.0, 800.0, 1500.0])          # MHz

bm.get_beam_positions(beams)                      # (N, 2) beam positions
bm.get_sensitivity(beams, positions, freqs)       # (M, N, K) sensitivities
bm.get_beam_widths(beams, freqs)                  # (N, K, 2) FWHM (E/W, N/S)

time = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
ra, dec = bm.get_equatorial_from_cartesian(0.01, -0.02, time)  # J2000, degrees
x, y = bm.get_cartesian_from_equatorial(ra, dec, time)
```

## Conventions

- **Positions** are telescope unit-sphere coordinates (`x_tel`, `y_tel`):
  direction cosines (not degrees), with `x` E/W and `y` N/S.
- **Frequencies** are in MHz.
- **Sensitivities** have shape (positions, beams, frequencies) and are 1 on axis.
- **Beam numbers** start at 0 at the centre of the field of view and increase
  with distance from the centre. Anywhere a model takes `beams`, you can pass
  beam numbers (integers) or beam positions (floats, shape (N, 2)).
- **Times** are UTC, as Unix seconds (float) or `datetime`.

## Configuration

Models take a config dict from `chord_frb_beam_model.config`:

- `pathfinder_config` (default): the CHORD pathfinder array.
- `full_config`: the full CHORD array.

A config is a plain dict, so copy and modify it for alternative configurations
(e.g. array size, feed spacing, beam layout, site).
