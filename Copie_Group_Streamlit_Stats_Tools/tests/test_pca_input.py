import unittest
import numpy as np
from tests.test_pairwise import pd,Path
from copie_stats.pca_input import clean_pca_csv

class PcaInputTests(unittest.TestCase):
    def test_missing_feature_constant_and_ids_visible(self):
        content=b'ID,Group,missing_value,constant,ok\ns1,A,1,7,2\ns2,A,,7,3\ns3,B,3,7,4\ns4,B,4,7,5\n'
        data,audit=clean_pca_csv(content)
        self.assertEqual(list(data.ID),['s1','s3','s4'])
        self.assertNotIn('constant',data)
        self.assertEqual(set(audit['ID or feature']),{'s2','constant'})
        self.assertIn('missing_value',audit.loc[audit['ID or feature']=='s2','Details'].iloc[0])

    def test_malformed_lines_not_silently_dropped(self):
        _,audit=clean_pca_csv(b'id,group,a,b\nx,A,1,2\ny,B,3,4,unexpected\n')
        malformed=audit[audit.Entity=='CSV record'].iloc[0]
        self.assertEqual(malformed['ID or feature'],'y')
        self.assertIn('Line 3',malformed.Details)
        with self.assertRaisesRegex(ValueError,'Malformed CSV'):
            clean_pca_csv(b'id,group,a\nx,A,"broken\n')

    def test_missing_metadata_not_converted_to_nan_class(self):
        data,audit=clean_pca_csv(b'id,group,a,b\nx,A,1,2\ny,,3,4\nz,B,5,6\n')
        self.assertNotIn('y',set(data.id))
        self.assertIn('Missing sample identifier or class',set(audit.Reason))

    def test_constant_rechecked_after_row_exclusion(self):
        data,audit=clean_pca_csv(b'id,group,a,b,c\nx,A,1,2,3\ny,A,1,3,4\nz,B,2,,5\n')
        self.assertNotIn('a',data)
        self.assertIn('Constant feature after sample exclusions',set(audit.Reason))

    def test_bundled_inputs_unchanged(self):
        root=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools/example_data'
        for file in root.glob('*.csv'):
            data,audit=clean_pca_csv(file.read_bytes())
            original=pd.read_csv(file).sort_values('SampleID',kind='stable')
            self.assertTrue(audit.empty)
            np.testing.assert_allclose(data.iloc[:,2:],original.iloc[:,2:])
