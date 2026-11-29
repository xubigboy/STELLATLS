import json, subprocess, sys, unittest
from pathlib import Path

class SyntheticExampleTest(unittest.TestCase):
    def test_example_matches_expected(self):
        root=Path(__file__).resolve().parent
        actual=json.loads(subprocess.check_output([sys.executable,str(root/'examples'/'run_synthetic_features.py')], text=True, encoding='utf8'))
        expected=json.loads((root/'examples'/'synthetic_features_expected.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(actual.keys(),expected.keys())
        for key in expected:
            if isinstance(expected[key],float): self.assertAlmostEqual(actual[key],expected[key],places=10,msg=key)
            else: self.assertEqual(actual[key],expected[key],key)
if __name__=='__main__': unittest.main()

