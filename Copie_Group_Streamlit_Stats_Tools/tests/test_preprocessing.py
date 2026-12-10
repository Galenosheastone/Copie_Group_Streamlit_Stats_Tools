import unittest
import numpy as np
from tests.test_pairwise import pd
from copie_stats.preprocessing import compute_normality_metrics,advanced_ranking,apply_transformations

class PreprocessingTests(unittest.TestCase):
    def test_shapiro_and_selected_anderson_affect_ranking(self):
        df=pd.DataFrame({'proportion_shapiro':[.9,.1],'avg_abs_skew':[.1,.1],
                         'mean_abs_excess_kurtosis':[.2,.2],'proportion_anderson':[.1,.9]})
        base=advanced_ranking(df)
        self.assertLess(base.overall_rank.iloc[0],base.overall_rank.iloc[1])
        both=advanced_ranking(df,do_anderson=True)
        self.assertEqual(both.overall_rank.iloc[0],both.overall_rank.iloc[1])
        self.assertIn('proportion_anderson_rank',both)

    def test_missing_metrics_cannot_win(self):
        df=pd.DataFrame({'proportion_shapiro':[np.nan,.9],'avg_abs_skew':[np.nan,.1],
                         'mean_abs_excess_kurtosis':[np.nan,.1]})
        ranked=advanced_ranking(df)
        self.assertTrue(np.isnan(ranked.overall_rank.iloc[0]))
        partial = df.copy(); partial.loc[0,'avg_abs_skew']=.1
        penalized=advanced_ranking(partial)
        self.assertGreater(penalized.overall_rank.iloc[0],penalized.overall_rank.iloc[1])
        missing=advanced_ranking(df.iloc[:1],True,True)
        self.assertTrue(missing.overall_rank.isna().all())
        self.assertEqual(len(missing.attrs['unavailable_metrics']),5)

    def test_absolute_kurtosis_and_canonical_keys(self):
        from scipy.stats import kurtosis
        rng=np.random.default_rng(42)
        frame=pd.DataFrame({'flat':rng.uniform(-1,1,200),'heavy':rng.laplace(size=200)})
        metrics=compute_normality_metrics(frame,list(frame),do_anderson=True)
        expected=np.mean([abs(kurtosis(frame[c])) for c in frame])
        self.assertAlmostEqual(metrics['mean_abs_excess_kurtosis'],expected)
        self.assertGreater(metrics['mean_abs_excess_kurtosis'],abs(metrics['avg_excess_kurtosis']))
        ranks=advanced_ranking(pd.DataFrame([metrics]),do_anderson=True)
        self.assertIn('proportion_shapiro_rank',ranks)
        self.assertIn('proportion_anderson_rank',ranks)

    def test_untestable_metrics_explicit(self):
        frame=pd.DataFrame({'missing':[np.nan]*5,'constant':[1]*5})
        result=compute_normality_metrics(frame,list(frame),True,True)
        self.assertTrue(all(np.isnan(v) for v in result.values()))

    def test_bundled_processing(self):
        from tests.test_pairwise import Path
        root=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools/example_data'
        for file in root.glob('*.csv'):
            data=pd.read_csv(file); features=list(data.columns[2:])
            result=apply_transformations(data,features,'Minimum / divisor',5,5,'PQN','glog','Autoscale (mean-center + unit variance)')
            self.assertTrue(np.isfinite(result[features]).all().all())
            self.assertEqual(result.shape,data.shape)
            np.testing.assert_allclose(result[features].mean(),0,atol=1e-8)
