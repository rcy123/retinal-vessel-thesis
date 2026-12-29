import unittest
import numpy as np
import cv2
from design import predict,fusion,VIEWS,FAMILIES


class Calibration(unittest.TestCase):
    def test_identity(self):
        # Unit ratio: same image, same model and grid in the A and B branches.
        x=np.random.default_rng(6).random((113,119),dtype=np.float32)
        views={key:x for parts in VIEWS.values() for key in parts}
        output=predict(views,1.,1.)
        for p in output.values():
            np.testing.assert_array_equal(x,p)

    def test_constant(self):
        # Replacing high frequencies leaves a constant input exactly at A.
        a=np.full((61,63),.48,dtype=np.float32)
        for sigma in [1.,1.49,2.,2.57,3.]:
            np.testing.assert_allclose(fusion(a,1-a,sigma),a,rtol=0,atol=1.e-6)

    def test_spectral_definition(self):
        rng=np.random.default_rng(22)
        a,b=[rng.random((91,82),dtype=np.float32) for i in range(2)]
        sig=2.5669
        blur=lambda t: cv2.GaussianBlur(t,(0,0),sig)
        np.testing.assert_allclose(fusion(a,b,sig),np.clip(blur(a)+b-blur(b),0,1),rtol=0,atol=1e-6)

    def test_view_design(self):
        keys=sorted({key for parts in VIEWS.values() for key in parts})
        p={k:np.full((24,24),(j+1)/15,dtype=np.float32) for j,k in enumerate(keys)}
        out=predict(p,2.,1.5)
        for family,(anchor,refs) in FAMILIES.items():
            self.assertNotIn(anchor,refs)
            self.assertTrue(set(refs).issubset(out))
        np.testing.assert_allclose(out['diameter'],(p['diam']+p['diam_mid'])/2)


if __name__=='__main__':
    unittest.main()
