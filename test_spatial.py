import unittest
import numpy as np
from src.spatial import assign_spatial_compartment, generate_candidate_tiles, map_patch_point_to_wsi, patient_level_endpoints

class SpatialTests(unittest.TestCase):
    def test_tile_coordinates(self):
        tiles=generate_candidate_tiles(np.ones((512,512),dtype=bool))
        tile=next(t for t in tiles if t['mask_x']==256 and t['mask_y']==0)
        self.assertEqual(map_patch_point_to_wsi(100,0,tile['x0'],tile['y0'],tile['wsi_scale']),(2848,0))
    def test_unknown_and_boundaries(self):
        self.assertEqual(assign_spatial_compartment(float('nan')), 'unknown')
        self.assertEqual(assign_spatial_compartment(float('inf')), 'unknown')
        self.assertEqual(assign_spatial_compartment(-500), 'invasive_margin')
        self.assertEqual(assign_spatial_compartment(501), 'intratumoral')
        result=patient_level_endpoints([{'compartment':'unknown'},{'compartment':'invalid'},{'compartment':'invasive_margin'}],0,0)
        self.assertEqual(result['unknown_count'],2)
        self.assertEqual(result['invasive_margin_count'],1)
        self.assertTrue(np.isnan(result['tls_density']))
        self.assertTrue(np.isnan(patient_level_endpoints([],1,0)['spatial_entropy']))

if __name__ == '__main__': unittest.main()

