import unittest
import numpy as np
from wsi_inference import spatial_maps, finite_json

class WsiSpatialTests(unittest.TestCase):
    def test_physical_distance_and_compartments(self):
        tissue=np.ones((25,25),bool); coverage=tissue.copy(); tumor=np.zeros_like(tissue);tumor[8:17,8:17]=True
        dist,areas,reason=spatial_maps(tissue,tumor,coverage,200.)
        self.assertIsNone(reason)
        self.assertGreater(dist[12,12],500)
        self.assertLess(dist[0,0],-500)
        self.assertEqual(dist[8,12],0)
        self.assertAlmostEqual(sum(areas.values()),625*0.04)
    def test_unprocessed_and_empty_are_unknown(self):
        tissue=np.ones((20,20),bool);coverage=tissue.copy();tumor=np.zeros_like(tissue);tumor[5:10,5:10]=True
        coverage[0,0]=False
        self.assertEqual(spatial_maps(tissue,tumor,coverage,1)[2],'unprocessed_tissue')
        coverage[:]=True;tumor[:]=False
        self.assertEqual(spatial_maps(tissue,tumor,coverage,1)[2],'empty_or_full_tumor_mask')
        self.assertIsNone(finite_json(float('nan')))
if __name__=='__main__':unittest.main()

