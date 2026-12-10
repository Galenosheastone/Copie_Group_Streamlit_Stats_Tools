"""Real Streamlit reruns with an injected uploaded file, not a mocked analysis UI."""
import importlib.util
import io
import unittest
from unittest.mock import patch
from tests.test_pairwise import Path,pd

READY=all(importlib.util.find_spec(name) is not None for name in ('streamlit','sklearn','seaborn','plotly'))
ROOT=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools'

class Upload(io.BytesIO):
    name='same.csv'

@unittest.skipUnless(READY,'Streamlit/model dependencies unavailable; rerun checks pending')
class UIStateTests(unittest.TestCase):
    def test_nmr_plot_change_retains_processed_result(self):
        from streamlit.testing.v1 import AppTest
        upload=Upload((ROOT/'example_data/EXAMPLE_DATA_GOOD_2group.csv').read_bytes())
        with patch('streamlit.file_uploader',return_value=upload):
            app=AppTest.from_file(str(ROOT/'pages/1_NMR_Processing_v2.8.py'),default_timeout=120).run()
            next(b for b in app.button if b.label=='Process Data').click().run()
            self.assertFalse(app.exception)
            before=app.session_state['nmr.processed'].copy()
            selector=next(s for s in app.selectbox if s.label=='Variable to plot')
            selector.select(selector.options[1]).run()
            self.assertFalse(app.exception)
            pd.testing.assert_frame_equal(before,app.session_state['nmr.processed'])
            self.assertTrue(any(s.label=='Heatmap Type' for s in app.selectbox))

    def test_pls_color_change_reuses_observed_fit(self):
        from streamlit.testing.v1 import AppTest
        from copie_stats import model_ui
        from copie_stats.modeling import run_analysis
        upload=Upload((ROOT/'example_data/EXAMPLE_DATA_GOOD_USE.csv').read_bytes())
        calls=[]
        def fit(*args,**kwargs):
            calls.append(1);kwargs.update(n_perm=0,max_components=1,trees=12)
            return run_analysis(*args,**kwargs)
        with patch('streamlit.file_uploader',return_value=upload),patch.object(model_ui,'run_analysis',side_effect=fit):
            app=AppTest.from_file(str(ROOT/'pages/4_PLSDA_streamlit_v3.1.py'),default_timeout=180).run()
            self.assertEqual(calls,[])
            next(b for b in app.button if b.label=='Run PLS-DA').click().run()
            self.assertFalse(app.exception)
            pred=app.session_state['pls.result']['prediction_test'].copy()
            app.session_state['pls.color.0']='#00ff00'
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(calls),1)
            import numpy as np
            np.testing.assert_array_equal(pred,app.session_state['pls.result']['prediction_test'])

    def test_pairwise_mann_whitney_ui_selector(self):
        from streamlit.testing.v1 import AppTest
        upload=Upload((ROOT/'example_data/EXAMPLE_DATA_GOOD_2group.csv').read_bytes())
        with patch('streamlit.file_uploader',return_value=upload):
            app=AppTest.from_file(str(ROOT/'pages/2_Pairwise_streamlit_v3.9.py'),default_timeout=120).run()
            next(s for s in app.selectbox if s.label=='Statistical test').select('Mann-Whitney')
            next(b for b in app.button if b.label=='Run analysis').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state['pairwise.signature'][1],'Mann-Whitney')
            self.assertEqual(len(app.session_state['pairwise.result'][1]),59)
