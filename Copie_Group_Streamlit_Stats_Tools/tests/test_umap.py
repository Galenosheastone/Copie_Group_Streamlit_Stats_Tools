import ast
import importlib.util
import io
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
from tests.test_pairwise import pd,Path
from copie_stats.umap_analysis import axis_correlations,coordinate_csv,interactive_exports,classifier_explanation,shap_matrix

class UmapTests(unittest.TestCase):
    def test_direct_axis_correlations(self):
        rng=np.random.default_rng(7); x=rng.normal(size=(30,5)); z=rng.normal(size=(30,2))
        np.testing.assert_allclose(axis_correlations(x,z),np.corrcoef(x.T,z.T)[:5,5:],atol=1e-15)
        x[:,0]=1
        self.assertTrue(np.isnan(axis_correlations(x,z)[0]).all())

    def test_parallel_in_memory_exports(self):
        def session(offset):
            # Both callers may name their upload 'data.csv'; names are not inputs.
            coords=np.arange(12).reshape(6,2)+offset
            return coordinate_csv(coords,[f"id{offset}-{i}" for i in range(6)],["A"]*3+["B"]*3)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b=list(pool.map(session,[0,100]))
        first,second=pd.read_csv(io.BytesIO(a)),pd.read_csv(io.BytesIO(b))
        self.assertEqual(first.UMAP1.iloc[0],0)
        self.assertEqual(second.UMAP1.iloc[0],100)
        self.assertFalse(set(first.SampleID).intersection(second.SampleID))

    def test_static_renderer_failure_keeps_html(self):
        class Figure:
            def to_html(self,**kwargs): return '<html>interactive</html>'
        with patch('copie_stats.umap_analysis.render_static_png',side_effect=RuntimeError('renderer unavailable')):
            html,png,error=interactive_exports(Figure())
        self.assertIn(b'interactive',html); self.assertIsNone(png)
        self.assertIn('renderer unavailable',error)

    def test_static_renderer_timeout_keeps_html_and_cleans_up(self):
        import subprocess
        from unittest.mock import Mock
        process=Mock(pid=123)
        process.communicate.side_effect=[subprocess.TimeoutExpired('renderer',30),(b'',b'')]
        figure=Mock()
        figure.to_html.return_value='<html>interactive</html>'
        figure.to_json.return_value='{}'
        with patch('copie_stats.umap_analysis.subprocess.Popen',return_value=process), patch('copie_stats.umap_analysis.os.killpg') as kill:
            html,png,error=interactive_exports(figure)
        self.assertIn(b'interactive',html)
        self.assertIsNone(png)
        self.assertIn('exceeded',error)
        self.assertEqual(process.communicate.call_count,2)
        kill.assert_called_once()

    def test_classifier_and_shap_feature_equivalence(self):
        seen={}
        class Classifier:
            def __init__(self,**kwargs): pass
            def fit(self,x,y): seen['model']=x.copy(); return self
        class Explainer:
            def __init__(self,model): pass
            def shap_values(self,x): seen['shap']=x.copy(); return np.zeros(x.shape)
        x=pd.DataFrame([[-1.,.5],[1.,-.5]],columns=['z_feature','a_feature'])
        with patch.dict('sys.modules',{'xgboost':types.SimpleNamespace(XGBClassifier=Classifier),'shap':types.SimpleNamespace(TreeExplainer=Explainer)}):
            classifier_explanation(x,np.array([0,1]),10,42)
        pd.testing.assert_frame_equal(seen['model'],seen['shap'])
        pd.testing.assert_frame_equal(seen['model'],x)

    def test_multiclass_shap_shapes(self):
        x=np.arange(24).reshape(3,4,2)
        current,multi=shap_matrix(x,3,4)
        legacy,_=shap_matrix([x[:,:,0],x[:,:,1]],3,4)
        np.testing.assert_array_equal(current,legacy); self.assertTrue(multi)
        with self.assertRaises(ValueError): shap_matrix(np.zeros((4,4)),3,4)

    @unittest.skipUnless(importlib.util.find_spec('streamlit'),'Streamlit unavailable; actual cache verification pending')
    def test_embedding_cache_includes_both_sliders(self):
        import streamlit as st
        root=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools'
        tree=ast.parse((root/'pages/7_UMAP_v2.0.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cached_embedding')
        calls=[]
        def embedding(features,dims,seed,n_neighbors,min_dist):
            calls.append((n_neighbors,min_dist)); return np.zeros((len(features),dims))
        ns={'st':st,'compute_umap':embedding}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<embedding cache>','exec'),ns)
        cached=ns['cached_embedding']; cached.clear()
        x=np.ones((20,4))
        cached(x,2,42,15,.1,"data-one"); cached(x,2,42,15,.1,"data-one")
        cached(x,2,42,16,.1,"data-one"); cached(x,2,42,16,.2,"data-one")
        self.assertEqual(calls,[(15,.1),(16,.1),(16,.2)])
        cached.clear()

    @unittest.skipUnless(all(importlib.util.find_spec(n) for n in ('xgboost','shap','sklearn')),'XGBoost/SHAP unavailable; real classifier explanations pending')
    def test_real_classifier_shap_for_both_examples(self):
        from copie_stats.umap_analysis import standardized_frame
        root=Path(__file__).resolve().parents[1]/'Copie_Group_Streamlit_Stats_Tools/example_data'
        for file in root.glob('*.csv'):
            data=pd.read_csv(file);scaled=standardized_frame(data.iloc[:,2:])
            labels,_=pd.factorize(data.iloc[:,1])
            values=classifier_explanation(scaled,labels,5,42)
            matrix,_=shap_matrix(values,len(data),data.shape[1]-2)
            self.assertTrue(np.isfinite(matrix).all())

    def test_concurrent_shap_figures_have_owned_labels_and_pngs(self):
        from copie_stats.umap_analysis import shap_distribution_figure,figure_png
        def render(label):
            x=pd.DataFrame({'feature_'+label:[-1.,0.,1.]})
            fig=shap_distribution_figure(np.array([[-.2],[0.],[.2]]),x,42)
            return [t.get_text() for t in fig.axes[0].get_yticklabels()],figure_png(fig)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first,second=list(pool.map(render,['one','two']))
        self.assertEqual(first[0],['feature_one']);self.assertEqual(second[0],['feature_two'])
        self.assertTrue(first[1].startswith(b'\x89PNG'));self.assertTrue(second[1].startswith(b'\x89PNG'))
        self.assertNotEqual(first[1],second[1])
