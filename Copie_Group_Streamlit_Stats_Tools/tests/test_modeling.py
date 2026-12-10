import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from tests.test_pairwise import pd,Path

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

@unittest.skipUnless(HAS_SKLEARN,"scikit-learn unavailable; full predictive validation pending")
class ModelingTests(unittest.TestCase):
    def setUp(self):
        from copie_stats import modeling
        self.m = modeling
        self.df = pd.read_csv(Path(__file__).resolve().parents[1]/"Copie_Group_Streamlit_Stats_Tools/example_data/EXAMPLE_DATA_GOOD_2group.csv")

    def run_model(self,frame=None,**kwargs):
        frame = self.df if frame is None else frame
        return self.m.run_analysis(frame,frame.columns[0],frame.columns[1],list(frame.columns[2:]),trees=12,n_perm=0,**kwargs)

    def test_heldout_r2_independent_calculation(self):
        r = self.run_model()
        true,pred = r["target_test"],r["prediction_test"]
        expected = 1-((true-pred)**2).sum()/((true-true.mean(axis=0))**2).sum()
        self.assertAlmostEqual(r["r2_test"],expected)
        self.assertNotAlmostEqual(r["r2_test"],1.)
        self.assertEqual(len(true),5)

    def test_permutations_preserve_observed_fit(self):
        args = (self.df,self.df.columns[0],self.df.columns[1],list(self.df.columns[2:]))
        a = self.m.run_analysis(*args,trees=12,n_perm=1)
        b = self.m.run_analysis(*args,trees=12,n_perm=3)
        np.testing.assert_array_equal(a["prediction_test"],b["prediction_test"])
        np.testing.assert_array_equal(a["scores_test"],b["scores_test"])
        model = b["model"]; heldout = self.df.iloc[b["test_indices"]][model.feature_names]
        expected = model.pls.transform(model.scaler.transform(model.selector.transform(heldout)))
        np.testing.assert_allclose(b["scores_test"],expected)
        np.testing.assert_allclose(model.predict(heldout[heldout.columns[::-1]]),b["prediction_test"])
        self.assertEqual(b["permutation_p"],(np.sum(b["permutation_scores"]>=b["q2"])+1)/4)

    def test_fold_fit_isolation_and_q2(self):
        original = self.m.fit_model; seen = []
        def capture(X,*args,**kwargs):
            seen.append(set(X.index)); return original(X,*args,**kwargs)
        with patch.object(self.m,"fit_model",side_effect=capture): r = self.run_model()
        train_set,test_set = set(r["train_indices"]),set(r["test_indices"])
        self.assertTrue(all(not test_set.intersection(s) for s in seen))
        for fold in r["cv"]["folds"]:
            expected = set(r["train_indices"][fold["train"]])
            self.assertIn(expected,seen)
            self.assertFalse(expected.intersection(r["train_indices"][fold["validation"]]))
        true=r["target_train"]; cv=r["cv"]
        expected=1-((true-cv["prediction"])**2).sum()/((true-cv["baseline"])**2).sum()
        self.assertAlmostEqual(r["q2"],expected)

    def test_multiclass_renaming_and_one_component(self):
        frame = pd.read_csv(Path(__file__).resolve().parents[1]/"Copie_Group_Streamlit_Stats_Tools/example_data/EXAMPLE_DATA_GOOD_USE.csv")
        renamed = frame.copy(); names = {g:f"class-{9-i}" for i,g in enumerate(frame.iloc[:,1].unique())}
        renamed.iloc[:,1] = renamed.iloc[:,1].map(names)
        a=self.run_model(frame,kind="pls",max_components=1)
        b=self.run_model(renamed,kind="pls",max_components=1)
        np.testing.assert_array_equal(a["test_indices"],b["test_indices"])
        np.testing.assert_allclose(a["prediction_test"],b["prediction_test"])
        self.assertEqual(a["scores_test"].shape[1],1)
        self.assertEqual(a["prediction_test"].shape[1],4)

    def test_grouped_split_boundaries(self):
        rng=np.random.default_rng(9)
        for design in ("grouped",):
            units=np.repeat(np.arange(20),2)
            y=np.repeat(np.tile([0,1],10),2) if design=="grouped" else np.tile([0,1],20)
            frame=pd.DataFrame({"id":range(40),"class":y,"unit":units,"a":y+rng.normal(0,.1,40),"b":rng.normal(size=40)})
            r=self.m.run_analysis(frame,"id","class",["a","b"],design=design,unit_col="unit",trees=12,n_perm=1)
            self.assertFalse(set(r["train_units"]).intersection(r["test_units"]))
            for fold in r["cv"]["folds"]:
                self.assertFalse(set(r["train_units"][fold["train"]]).intersection(r["train_units"][fold["validation"]]))

    def test_pls_tuning_repeated_inside_cv_and_permutations(self):
        original=self.m.tune_components; seen=[]
        def capture(X,*args,**kwargs):
            seen.append(set(X.index)); return original(X,*args,**kwargs)
        with patch.object(self.m,"tune_components",side_effect=capture):
            r=self.m.run_analysis(self.df,self.df.columns[0],self.df.columns[1],list(self.df.columns[2:]),kind="pls",max_components=2,n_perm=1)
        self.assertEqual(len(seen),2*len(r["cv"]["folds"])+1)
        self.assertTrue(all(not set(r["test_indices"]).intersection(s) for s in seen))

    def test_grouped_metrics_weight_each_unit_once(self):
        rng = np.random.default_rng(3)
        units = np.repeat(np.arange(24), np.tile([1,2,5],8))
        labels = (units % 2).astype(int)
        frame = pd.DataFrame({"id":range(len(units)),"class":labels,"unit":units,
                              "x":labels+rng.normal(0,.9,len(units)),"z":rng.normal(size=len(units))})
        r = self.m.run_analysis(frame,"id","class",["x","z"],design="grouped",unit_col="unit",trees=12,n_perm=1)
        test_units = r["test_units"]
        means = np.array([r["prediction_test"][test_units == u].mean(axis=0) for u in pd.unique(test_units)])
        true = np.array([[labels[units == u][0]] for u in pd.unique(test_units)])
        expected = 1-np.square(true-means).sum()/np.square(true-true.mean(axis=0)).sum()
        self.assertAlmostEqual(r["r2_test"],expected)
        self.assertEqual(r["confusion"].sum(),len(pd.unique(test_units)))
        for fold in r["cv"]["folds"]:
            train_units = r["train_units"][fold["train"]]
            y = r["y_train"][fold["train"]]
            mean = np.mean([y[train_units == u][0] for u in pd.unique(train_units)])
            np.testing.assert_allclose(r["cv"]["baseline"][fold["validation"]],mean)
        cv = r["cv"]["evaluation"]
        expected_q2 = 1-np.square(cv["target"]-cv["prediction"]).sum()/np.square(cv["target"]-cv["baseline"]).sum()
        self.assertAlmostEqual(r["q2"],expected_q2)
