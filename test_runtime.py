import unittest
from pathlib import Path
import numpy as np
import torch
from src.runtime import load_config, image_tensor, load_checkpoint, make_model

class RuntimeTests(unittest.TestCase):
    def setUp(self): self.config=load_config(Path(__file__).with_name('config.json'))
    def test_preprocessing(self):
        img=np.full((1,2,2,3),255,np.uint8)
        self.assertTrue(torch.all(image_tensor(img,self.config)==1))
        self.config['preprocessing']['normalization']='imagenet'
        self.assertAlmostEqual(float(image_tensor(img,self.config)[0,0,0,0]),(1-.485)/.229,places=5)
        with self.assertRaises(ValueError): image_tensor(np.full((1,2,2,3),2.,np.float32),self.config)
    def test_shape_and_preprocessing_checkpoint_identity(self):
        model=make_model('tumor_bed','research')
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.pt'
            torch.save({'task':'maturity','variant':'research','model':model.state_dict()},p)
            with self.assertRaises(ValueError): load_checkpoint(model,p,'tumor_bed','research')
if __name__=='__main__': unittest.main()

