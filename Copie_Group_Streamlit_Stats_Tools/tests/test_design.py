import unittest
import numpy as np
from tests.test_pairwise import pd
from copie_stats.design import validate_design,permute_labels,q2_from_predictions,permutation_pvalue

class DesignTests(unittest.TestCase):
    def test_grouped_shuffle_moves_whole_units(self):
        units = np.repeat(np.arange(8),[1,2,3,4,1,2,3,4])
        y = np.repeat([0,0,0,0,1,1,1,1],[1,2,3,4,1,2,3,4])
        out = permute_labels(y,units,"grouped",np.random.default_rng(42))
        self.assertTrue(any(out != y))
        self.assertEqual(sorted(out[units==u][0] for u in np.unique(units)),[0]*4+[1]*4)
        self.assertTrue(all(len(np.unique(out[units==u]))==1 for u in np.unique(units)))

    def test_reject_invalid_designs(self):
        for y,units,design in [([0,1,0,1],[1,1,2,2],"grouped"),([0,1,0],[1,1,2],"paired"),
                               ([0,1,0,1],[1,1,None,2],"paired"),([0,1,2,0,1,2],[1,1,1,2,2,2],"paired")]:
            with self.assertRaises(ValueError): validate_design(y,units,design)

    def test_q2_pooled_baseline(self):
        y = np.eye(3)[[0,1,2,0]]; pred = y*.8+.1; baseline = np.tile([.5,.25,.25],(4,1))
        expected = 1-np.sum((y-pred)**2)/np.sum((y-baseline)**2)
        self.assertEqual(q2_from_predictions(y,pred,baseline),expected)
        with self.assertRaises(ValueError): q2_from_predictions(y,pred.ravel(),baseline)

    def test_sampled_pvalue_correction(self):
        self.assertEqual(permutation_pvalue(.9,[.1,.2,.9]),.5)
        self.assertEqual(permutation_pvalue(.9,[.1,.2]),1/3)
        self.assertTrue(np.isnan(permutation_pvalue(.9,[])))
        with self.assertRaises(ValueError): permutation_pvalue(.9,[np.nan])
