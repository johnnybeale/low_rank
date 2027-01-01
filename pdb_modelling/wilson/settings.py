"""settings for CarH diffraction models and independent shell checks"""

from __future__ import annotations

from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
STATE_SET: Final = "states_clean"
DONOR_DIR: Final = ROOT / "sf_data" / "donors"
OUTPUT_DIR: Final = ROOT / "wilson_validation"
PARAMETERS: Final = OUTPUT_DIR / "parameters.csv"
DONORS_PER_LIMIT: Final = 3
# All limits in Å. Each entry defines the upper edge of the withheld outer
# band and the two edges of a lower-resolution band for the intensity ratio.
BANDS: Final = {
    1.0: (1.05, 1.50, 1.55),
    1.5: (1.55, 2.00, 2.10),
    2.0: (2.10, 2.50, 2.75),
    2.5: (2.60, 3.00, 3.10),
    3.0: (3.10, 3.40, 3.50),
}
LOW_RESOLUTION: Final = 3.5
ALTERNATE_LOW_RESOLUTION: Final = 4.0
SHELL_COUNT: Final = 40
# Root search interval for the mean dark-state B, in Å².
MINIMUM_MEAN: Final = 1.0
MAXIMUM_MEAN: Final = 200.0
FIT_TOLERANCE: Final = 0.0001
VALIDATION_REPLICATES: Final = 10
DONOR_SEED_OFFSET: Final = 1000
OUTER_QUANTILE: Final = 0.95
# Allow for finite precision of Gemmi's density grid and float32 atomic Bs.
MAX_SLOPE_RESIDUAL: Final = 0.01
DIRECT_SAMPLE_SIZE: Final = 32
DIRECT_SAMPLE_SEED: Final = 18
MAX_DIRECT_ERROR: Final = 0.002  # relative L2 error of the FFT vs direct summation
