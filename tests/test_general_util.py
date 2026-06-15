import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.general_util import format_send_time


class GeneralUtilTests(unittest.TestCase):
    def test_format_send_time_keeps_space_between_day_and_hour_after_20(self):
        timestamp_ms = 1778155200123

        self.assertEqual(format_send_time(timestamp_ms), "2026-05-07 20:00:00.123")


if __name__ == "__main__":
    unittest.main()
