"""Load the shared preprocessing CLI from the repository root."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_data import denseuav_test_main, stage2_preprocess_main
