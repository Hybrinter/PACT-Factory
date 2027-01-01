"""The fixed values, made by `tools/fix.py` from fixed_values.json. Change that book."""

import math
from typing import Final

from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds

HIGHEST_RATE: Final = RadiansPerSecond(math.radians(5))
OBSERVING_RATE: Final = RadiansPerSecond(math.radians(3))
STOW_RATE: Final = RadiansPerSecond(math.radians(2))
SEARCH_RATE: Final = RadiansPerSecond(math.radians(1))
DIAGNOSIS_RATE: Final = RadiansPerSecond(math.radians(1))
SLOWEST_RATE: Final = RadiansPerSecond(math.radians(0.01))
BRAKING_FACTOR: Final = 4
NEAR_REFERENCE: Final = Radians(math.radians(1))
LOOK_BACK: Final = Radians(math.radians(5))
REFERENCE: Final = Radians(math.radians(3))
MOUNT_PITCH: Final = Radians(math.radians(7.99))
DRIVE_BYTES: Final = 4000000000000
CONTACT_LIMIT: Final = Seconds(1814400)
LONGEST_INITIALIZATION: Final = Seconds(120)
LONGEST_DIAGNOSIS: Final = Seconds(300)
LONGEST_STOW: Final = Seconds(300)
