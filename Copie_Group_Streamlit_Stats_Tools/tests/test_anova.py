import unittest
import numpy as np
from scipy.stats import f_oneway,false_discovery_control
from tests.test_pairwise import pd,Path
from copie_stats.pairwise import melt_long,annotation_records
from copie_stats.anova import run_anova,followup_contrasts,heatmap_annotations

class AnovaTests(unittest.TestCase):
    def test_omnibus_bh_including_missing_feature(self):
        data=pd.DataFrame({'id':range(9),'group':np.repeat(['A','B','C'],3),
                           'A_missing':[np.nan]*9,'signal':[1,2,3,8,9,10,15,16,17],'null':[1,2,3]*3})
        result=run_anova(melt_long(data)).set_index('Metabolite')
        self.assertTrue(np.isnan(result.loc['A_missing','BH-adjusted omnibus p-value']))
        raw=result['Raw omnibus p-value'].dropna()
        np.testing.assert_allclose(result.loc[raw.index,'BH-adjusted omnibus p-value'],false_discovery_control(raw.to_numpy()))
        self.assertAlmostEqual(result.loc['signal','Raw omnibus p-value'],f_oneway([1,2,3],[8,9,10],[15,16,17]).pvalue)

    def test_displayed_cluster_order_and_contrast_identity(self):
        displayed=pd.DataFrame([[2.,3.,1.],[6.,7.,5.]],index=['met_B','met_A'],columns=['B','C','A'])
        contrasts=pd.DataFrame([{'Metabolite':'met_A','Group 1':'A','Group 2':'B','Raw p-value':.012},
                                {'Metabolite':'met_A','Group 1':'A','Group 2':'C','Raw p-value':.34}])
        cells=heatmap_annotations(displayed,contrasts)
        target=next(x for x in cells if x['metabolite']=='met_A' and x['group']=='A')
        self.assertEqual((target['x'],target['y']),(2.5,1.5))
        self.assertIn('A vs B: raw p=0.012',target['text'])
        self.assertIn('A vs C: raw p=0.34',target['text'])
        self.assertEqual(annotation_records(contrasts,'met_A','Raw p-value')[0][1],.012)

    def test_both_bundled_files(self):
        root=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools/example_data'
        for file in root.glob('*.csv'):
            long=melt_long(pd.read_csv(file));result=run_anova(long)
            self.assertEqual(len(result),59)
            contrasts=followup_contrasts(long,result.Metabolite.head(3),list(pd.unique(long.Group)))
            k=long.Group.nunique()
            self.assertEqual(len(contrasts),3*k*(k-1)//2)
            self.assertTrue(contrasts['Raw p-value'].notna().all())
