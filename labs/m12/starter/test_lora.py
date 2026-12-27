"""Three cases your trainable_weights must pass. Run from labs/:  uv run python -m unittest m12/work/test_lora.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lora import trainable_weights  # noqa: E402

ONE = [{"name": "q_proj", "in": 100, "out": 50, "count": 1}]
TWO = [{"name": "q_proj", "in": 100, "out": 50, "count": 3}, {"name": "down_proj", "in": 400, "out": 100, "count": 3}]
# The seven adapted layers of the course's model: 28 blocks, each holding all seven.
REAL = [{"name": n, "in": i, "out": o, "count": 28} for n, i, o in (
    ("q_proj", 2048, 2048), ("k_proj", 2048, 1024), ("v_proj", 2048, 1024), ("o_proj", 2048, 2048),
    ("gate_proj", 2048, 6144), ("up_proj", 2048, 6144), ("down_proj", 6144, 2048))]


class TrainableWeights(unittest.TestCase):
    def test_one_layer_is_rank_times_inputs_plus_outputs(self):
        self.assertEqual(trainable_weights(ONE, 4), 4 * (100 + 50))

    def test_every_copy_of_a_layer_has_its_own_adapter(self):
        self.assertEqual(trainable_weights(TWO, 2), 2 * (150 + 500) * 3)

    def test_the_real_layers_at_rank_16(self):
        self.assertEqual(trainable_weights(REAL, 16), 17_432_576)


if __name__ == "__main__":
    unittest.main()
