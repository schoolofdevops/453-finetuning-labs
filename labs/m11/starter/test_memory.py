"""Three cases your estimate_gb must pass. Run from labs/:  uv run python -m unittest m11/work/test_memory.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory import estimate_gb  # noqa: E402

PARTS = [
    {"name": "embedding table", "parameters": 1_000_000_000, "quantised": False},
    {"name": "all other weights", "parameters": 2_000_000_000, "quantised": True},
]


class EstimateGb(unittest.TestCase):
    def test_bf16_is_two_bytes_per_weight(self):
        self.assertAlmostEqual(estimate_gb(PARTS, "bf16"), 6.0)

    def test_nf4_keeps_the_part_that_is_not_quantised_at_16_bits(self):
        # 1e9 weights x 2 bytes + 2e9 weights x 0.5 byte = 3.0 GB
        self.assertAlmostEqual(estimate_gb(PARTS, "nf4"), 3.0)

    def test_nf4_when_every_part_is_quantised(self):
        every = [{"name": "all", "parameters": 2_000_000_000, "quantised": True}]
        self.assertAlmostEqual(estimate_gb(every, "nf4"), 1.0)


if __name__ == "__main__":
    unittest.main()
