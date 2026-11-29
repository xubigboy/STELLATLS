import json
import unittest
from pathlib import Path
import numpy as np
from src.ops import tumor_bed_context

class ConfigurationTests(unittest.TestCase):
    def test_gate_tb_default_matches_config_and_boundary(self):
        config = json.loads(Path('config.json').read_text(encoding='utf-8'))
        self.assertEqual(config['tumor_bed']['semantic_threshold'], 0.5)
        out = tumor_bed_context(np.array([[0.49, 0.50, 0.54]]), np.zeros((1, 3)))
        np.testing.assert_array_equal(out['semantic_mask'], [[False, True, True]])
        self.assertEqual(config['maturity']['final_prediction'], 'categorical_argmax')
        self.assertFalse(config['maturity']['quality_conditioned_probability_fusion'])

if __name__ == '__main__': unittest.main()

