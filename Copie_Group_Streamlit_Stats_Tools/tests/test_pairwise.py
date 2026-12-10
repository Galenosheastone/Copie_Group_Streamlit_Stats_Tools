import sys
from pathlib import Path
import unittest
import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Copie_Group_Streamlit_Stats_Tools"))
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, ttest_ind
from copie_stats.pairwise import (TEST_LABELS, annotation_records, annotate_axis, bh_adjust,
                                 melt_long, pw_and_fdr_global, pw_and_fdr_local, test_pair as calculate_pair)


class PairwiseTests(unittest.TestCase):
    def setUp(self):
        self.long = melt_long(pd.DataFrame({"ID": range(12), "Group": ["A"]*6+["B"]*6,
                         "A_missing": [np.nan]*12,
                         "B_differential": [1, 2, 3, 2, 1, 2, 15, 18, 16, 17, 15, 19],
                         "C_null": [1, 2, 3, 2, 1, 2]*2}))

    def test_finite_values_keep_names(self):
        result = pw_and_fdr_global(self.long, "welch", ("A", "B")).set_index("Metabolite")
        raw = result["Raw p-value"].dropna()
        np.testing.assert_allclose(result.loc[raw.index, "BH-adjusted p-value"],
                                   false_discovery_control(raw.to_numpy()))
        self.assertTrue(np.isnan(result.loc["A_missing", "BH-adjusted p-value"]))
        self.assertLess(result.loc["B_differential", "BH-adjusted p-value"], .05)
        self.assertEqual(result.loc["C_null", "BH-adjusted p-value"], 1.)

    def test_bundled_csv_families(self):
        root = Path(__file__).resolve().parents[1] / "Copie_Group_Streamlit_Stats_Tools/example_data"
        for file in root.glob("*.csv"):
            long = melt_long(pd.read_csv(file))
            pair = tuple(pd.unique(long.Group)[:2])
            for test in TEST_LABELS.values():
                result = pw_and_fdr_global(long, test, pair)
                self.assertEqual(len(result), 59)
                self.assertTrue(result["Raw p-value"].notna().all())
                np.testing.assert_allclose(result["BH-adjusted p-value"],
                                           false_discovery_control(result["Raw p-value"].to_numpy()))

    @unittest.skipUnless(importlib.util.find_spec("statsmodels"), "statsmodels unavailable")
    def test_independent_statsmodels_named_results(self):
        from statsmodels.stats.multitest import multipletests
        contrasts = melt_long(pd.DataFrame({"ID": range(8), "Group": ["A", "A", "B", "B", "B", "C", "C", "C"],
                                             "met": [np.nan, np.nan, 1, 2, 3, 10, 11, 12]}))
        for result in (pw_and_fdr_global(self.long, "welch", ("A", "B")),
                       pw_and_fdr_local(self.long, "welch"),
                       pw_and_fdr_local(contrasts, "welch"),
                       pw_and_fdr_global(self.long[self.long.Metabolite == "A_missing"], "welch", ("A", "B"))):
            families = [result] if len(result.Family.unique()) and result.Family.iloc[0].startswith("Across metabolites") else [g for _, g in result.groupby("Metabolite")]
            for family in families:
                raw = family["Raw p-value"]
                valid = np.isfinite(raw)
                if valid.any():
                    expected = pd.Series(multipletests(raw[valid], method="fdr_bh")[1], index=raw[valid].index)
                    pd.testing.assert_series_equal(family.loc[valid, "BH-adjusted p-value"], expected, check_names=False)
                else:
                    self.assertTrue(family["BH-adjusted p-value"].isna().all())

    def test_invalid_contrast_before_valid(self):
        frame = pd.DataFrame({"ID": range(8), "Group": ["A", "A", "B", "B", "B", "C", "C", "C"],
                              "met": [np.nan, np.nan, 1, 2, 3, 10, 11, 12]})
        out = pw_and_fdr_local(melt_long(frame), "welch").set_index(["Group 1", "Group 2"])
        self.assertTrue(np.isnan(out.loc[("A", "B"), "BH-adjusted p-value"]))
        self.assertAlmostEqual(out.loc[("B", "C"), "BH-adjusted p-value"], ttest_ind([1,2,3],[10,11,12],equal_var=False).pvalue)

    def test_empty_family_and_nonfinite(self):
        out = pw_and_fdr_global(self.long[self.long.Metabolite == "A_missing"], "student", ("A", "B"))
        self.assertTrue(out["BH-adjusted p-value"].isna().all())
        self.assertTrue(bh_adjust(pd.Series([np.nan, np.inf, -1., 2.])).isna().all())
        self.assertEqual(len(bh_adjust(pd.Series([], dtype=float))), 0)

    def test_all_selector_labels(self):
        x, y = [1, 2, 4], [4, 8, 12]
        expected = [ttest_ind(x,y,equal_var=True).pvalue, ttest_ind(x,y,equal_var=False).pvalue,
                    mannwhitneyu(x,y,alternative="two-sided").pvalue]
        for label, p in zip(TEST_LABELS, expected):
            self.assertAlmostEqual(calculate_pair(x,y,TEST_LABELS[label])[0],p)
        with self.assertRaises(ValueError):
            calculate_pair(x,y,"bad")

    def test_annotation_uses_table_entry(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        result = pw_and_fdr_global(self.long, "welch", ("A", "B"))
        entry = result[result.Metabolite == "B_differential"].iloc[0]
        fig, ax = plt.subplots()
        try:
            records = annotate_axis(ax,result,"B_differential",["B","A"])
            self.assertEqual(records[0][1],entry["BH-adjusted p-value"])
            self.assertEqual(ax.texts[0].get_text(),annotation_records(result,"B_differential")[0][2])
        finally:
            plt.close(fig)

    def test_explicit_pair_four_groups(self):
        extra = self.long.copy()
        extra.Group = extra.Group.map({"A":"C","B":"D"})
        out = pw_and_fdr_global(pd.concat([self.long,extra]),"welch",("B","D"))
        self.assertEqual(len(out),3)
        self.assertTrue((out["Raw p-value"].dropna() == 1).all())

    def test_untestable_feature_has_safe_plot(self):
        import ast
        import matplotlib.pyplot as plt
        page = Path(__file__).resolve().parents[1] / "Copie_Group_Streamlit_Stats_Tools/pages/2_Pairwise_streamlit_v3.9.py"
        function = next(n for n in ast.parse(page.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "boxplot")
        namespace = {"np": np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(page), "exec"), namespace)
        fig, ax = plt.subplots()
        try:
            results = pw_and_fdr_global(self.long, "welch", ("A", "B"))
            namespace["boxplot"](ax, self.long, "A_missing", ["A", "B"], {}, results, 12)
            self.assertIn("untestable", ax.texts[0].get_text())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
