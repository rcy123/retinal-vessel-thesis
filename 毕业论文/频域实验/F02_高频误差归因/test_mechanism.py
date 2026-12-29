import unittest
import numpy as np
import cv2
from mechanism import components, describe, matched, auc, structure, distance, compare
from skimage.morphology import skeletonize


class Accounting(unittest.TestCase):
    def test_budget(self):
        p=np.array([[1.,.5,.5],[.5,.4,.3]])
        f=np.array([[0,1,1],[1,1,1]],bool)
        got,meta=matched(p,f,2)
        self.assertEqual(meta,(.5,3,2))
        self.assertEqual(np.flatnonzero(got).tolist(),[1,2])
        for n in (0,1,4,5):
            self.assertEqual(matched(p,f,n)[0].sum(),n)

    def test_auc(self):
        y=np.array([0,1,1,0],bool)
        self.assertEqual(auc(y.astype(float),y),1)
        self.assertEqual(auc(np.ones(4),y),.5)
        self.assertTrue(np.isnan(auc(np.ones(4),~(y|~y))))

    def test_connections(self):
        f=np.ones((24,30),bool)
        line=np.zeros_like(f)
        line[12,3:26]=True
        cut=line.copy()
        cut[12,13:16]=False
        old,new=describe(line,f),describe(cut,f)
        self.assertEqual(old.endpoints,2)
        self.assertEqual(new.endpoints,4)
        self.assertEqual(structure(old,new,components(line))['split_groups'],1)
        self.assertEqual(structure(new,old,components(cut))['merge_groups'],1)
        self.assertEqual(structure(new,old,components(line))['merge_groups'],0)
        self.assertEqual(structure(old,new,components(cut))['split_groups'],0)
        cut[4,3:6]=True
        self.assertEqual(describe(cut,f).n_frag,1)
        self.assertEqual(describe(cut,f).endpoints,4)
        self.assertEqual(distance(line)[10,13],2)

    def test_identities(self):
        rng=np.random.default_rng(48)
        for _ in range(12):
            f=np.ones((30,32),bool)
            gt=rng.random(f.shape)>.7
            y2=rng.random(f.shape)>.6
            thin=gt & (rng.random(f.shape)>.5)
            zone=cv2.dilate(thin.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
            gm=(gt,f,skeletonize(gt),thin,zone,gt,f,gt)
            def metrics(p):
                return dict(thin_dice=2*np.sum(p.mask&thin)/(np.sum(thin)+np.sum(p.mask&zone)),
                            eq_dice=2*np.sum(p.mask&gt)/(np.sum(gt)+p.count),
                            skel_precision=np.mean(gt[p.sk]))
            x=describe(rng.random(f.shape)>.7,f)
            y=describe(rng.random(f.shape)>.8,f)
            for new in (y,x):
                out,_=compare(x,new,gm,distance(gt),components(gt),y2,2.,metrics(x),metrics(new))
                self.assertLess(out['max_residual'],1e-12)
                if new is x:
                    self.assertEqual(out['px_add_n'],0)
                    self.assertTrue(np.isnan(out['sk_add_rate_inside']))


if __name__=='__main__':
    unittest.main()
