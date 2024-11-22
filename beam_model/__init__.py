from .base import *
from .utils import *
from .formed import (
    FFTFormedSincBeamModel,
    FFTFormedSincNSBeamModel,
    FFTFormedActualBeamModel,
    TiedArrayBeamModel,
    TiedArraySincNSBeamModel,
)
from .composite import (
    CompositeBeamModel,
    CompositeAccurateBeamModel_v3,
    MostAccurateCompositeBeamModel,
    FutureCompositeBeamModel,
    FutureMostAccurateCompositeBeamModel,
    TiedArrayCompositeBeamModel,
)

from .config import current_config, current_model_name

current_model_class = globals()[current_model_name]
