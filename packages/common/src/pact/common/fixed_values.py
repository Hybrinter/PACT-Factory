"""The fixed values, made by `tools/fix.py` from fixed_values.json. Change that book."""

import math
from typing import Final

from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds

MAX_GIMBAL_DRIVER_RATE: Final = RadiansPerSecond(math.radians(5))
MAX_GIMBAL_OBSERVING_RATE: Final = RadiansPerSecond(math.radians(3))
MAX_GIMBAL_STOW_RATE: Final = RadiansPerSecond(math.radians(2))
MAX_GIMBAL_SEARCH_RATE: Final = RadiansPerSecond(math.radians(1))
MAX_GIMBAL_DIAGNOSIS_RATE: Final = RadiansPerSecond(math.radians(1))
MIN_GIMBAL_DRIVER_RATE: Final = RadiansPerSecond(math.radians(0.01))
GIMBAL_BRAKING_SAFETY_FACTOR: Final = 4
REFERENCE_MARK_ANGLE_MARGIN: Final = Radians(math.radians(1))
SEARCH_LOOK_BACK_ANGLE: Final = Radians(math.radians(5))
REFERENCE_MARK_ANGLE: Final = Radians(math.radians(3))
MOUNT_PITCH_ANGLE: Final = Radians(math.radians(7.99))
IMAGERY_DRIVE_BYTES: Final = 4000000000000
GROUND_CONTACT_TIMEOUT: Final = Seconds(1814400)
MAX_INITIALIZATION_DURATION: Final = Seconds(120)
MAX_DIAGNOSIS_DURATION: Final = Seconds(300)
MAX_STOW_DURATION: Final = Seconds(300)
