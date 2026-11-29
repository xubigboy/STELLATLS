import unittest
import numpy as np
from src.clinical_features import calculate_features, locked_ai_tls_score

class FeatureTests(unittest.TestCase):
    def test_features_and_unknown(self):
        nodes=[{'maturity':'E-TLS','compartment':'intratumoral','area_mm2':0.2,'signed_distance_um':600,'x_um':0,'y_um':0},
               {'maturity':'SFL-TLS','compartment':'unknown','area_mm2':0.1,'signed_distance_um':float('nan'),'x_um':1000,'y_um':0}]
        r=calculate_features(nodes,4,{'intratumoral':2,'invasive_margin':0,'peritumoral':2},spatial_evaluable=True)
        self.assertAlmostEqual(r['tls_area_fraction'],0.075)
        self.assertEqual(r['e_tls_ratio'],0.5)
        self.assertEqual(r['unknown_count'],1)
        self.assertEqual(r['E-TLS_intratumoral_density_per_mm2'],0.5)
        self.assertTrue(np.isnan(r['SFL-TLS_invasive_margin_density_per_mm2']))
        self.assertTrue(np.isnan(r['median_signed_distance_um']))
        self.assertAlmostEqual(r['clark_evans_index'], 1000/(0.5/np.sqrt(2/4e6)))
    def test_score_and_empty(self):
        r=calculate_features([],4,{},spatial_evaluable=False)
        self.assertEqual(r['spatial_entropy'],0)
        self.assertEqual(r['e_tls_ratio'],0)
        self.assertTrue(np.isnan(r['clark_evans_index']))
        s=locked_ai_tls_score(.4,.2,e_mean=.3,e_sd=.1,sfl_mean=.1,sfl_sd=.1,raw_mean=0,raw_sd=1)
        self.assertAlmostEqual(s['raw_score'],0.67907814-0.23477126)
        with self.assertRaises(ValueError): locked_ai_tls_score(.4,.2,e_mean=.3,e_sd=0,sfl_mean=.1,sfl_sd=.1,raw_mean=0,raw_sd=1)
if __name__ == '__main__': unittest.main()

