# Synthetic AU/category fixtures, never used in research results.
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.stats import pointbiserialr,wilcoxon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from au_emotion_correlations import point_biserial_categories,correlation_inference,au_mapping,signed_rank_inference


class CategoryCorrelationTests(unittest.TestCase):
    def test_coefficients_match_direct_point_biserial(self):
        x=np.random.default_rng(5).normal(size=(8,6))
        got=point_biserial_categories(x)
        labels=np.tile(np.arange(6),8)
        for c in range(6):self.assertAlmostEqual(got[c],pointbiserialr(labels==c,x.ravel()).statistic,places=12)

    def test_cluster_bootstrap_keeps_all_categories_together(self):
        x=np.random.default_rng(8).normal(size=(7,12))
        indices=np.array([[0,0,3,4,4,6,1],[2,1,1,5,3,0,0]])
        vectorized=point_biserial_categories(x[indices])
        for i,draw in enumerate(indices):
            np.testing.assert_allclose(vectorized[i],point_biserial_categories(x[draw]),atol=1e-13)

    def test_constant_measurement_is_undefined(self):
        cfg=dict(seed=20261116,bootstrap_resamples=100,permutations=100)
        result=correlation_inference(np.ones((7,12)),cfg,'synthetic')
        self.assertTrue(np.isnan(result['r']).all())
        self.assertTrue(np.isnan(result['p']).all())

    def test_target_effect_and_permutation_reproducibility(self):
        x=np.zeros((12,12));x[:,0]=1
        cfg=dict(seed=20261116,bootstrap_resamples=100,permutations=100)
        a=correlation_inference(x,cfg,'synthetic')
        b=correlation_inference(x,cfg,'synthetic')
        self.assertAlmostEqual(a['r'][0],1)
        self.assertLess(a['p'][0],.05)
        np.testing.assert_array_equal(a['p'],b['p'])
        np.testing.assert_array_equal(a['ci_low'],b['ci_low'])

    def test_all_exported_columns_included(self):
        m=au_mapping()
        self.assertEqual(m.groupby('modality').size().to_dict(),{'intensity':29,'occurrence':58})
        self.assertEqual(len(m[(m.toolkit=='openface_2.2')&(m.modality=='intensity')]),17)

    def test_wilcoxon_handles_ties_and_direction(self):
        a=np.zeros(8);b=np.array([0.,1.,-1.,2.,-3.,2.,4.,1.])
        cfg=dict(seed=20261116,permutations=200)
        got=signed_rank_inference(a,b,cfg,'synthetic')
        self.assertEqual(got['wilcoxon_statistic'],wilcoxon(b,zero_method='wilcox',method='asymptotic').statistic)
        self.assertEqual(got['n_zero_differences'],1)
        self.assertGreater(got['rank_biserial_r'],0)
        reverse=signed_rank_inference(b,a,cfg,'synthetic')
        self.assertAlmostEqual(reverse['rank_biserial_r'],-got['rank_biserial_r'])
        self.assertEqual(reverse['p_value'],got['p_value'])

    def test_all_zero_wilcoxon_is_labeled(self):
        cfg=dict(seed=20261116,permutations=100)
        result=signed_rank_inference(np.zeros(5),np.zeros(5),cfg,'synthetic')
        self.assertEqual(result['p_value'],1)
        self.assertTrue(np.isnan(result['rank_biserial_r']))


if __name__=='__main__':unittest.main()
