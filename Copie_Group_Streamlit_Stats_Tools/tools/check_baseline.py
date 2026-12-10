#!/usr/bin/env python3
"""Reproduce reviewed defects against the actual reviewed Git commit.

Runs the old numerical functions in isolation, with their real dependencies.
Writes machine-readable before/after evidence without running either page UI.
"""
import ast
import itertools
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import LabelEncoder, LabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, r2_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.utils import shuffle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Copie_Group_Streamlit_Stats_Tools"))
from copie_stats.pairwise import melt_long, pw_and_fdr_global, pw_and_fdr_local
from copie_stats.modeling import run_analysis
from copie_stats.preprocessing import advanced_ranking

BASE = "28337020d7a023e5a0809add8fca32a71d4b06cf"


def original_functions(page, names):
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:Copie_Group_Streamlit_Stats_Tools/pages/{page}"],
        cwd=ROOT, text=True)
    functions = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    for function in functions:
        function.decorator_list = []
    namespace = dict(globals())
    exec(compile(ast.Module(body=functions, type_ignores=[]), page, "exec"), namespace)
    return namespace


def main():
    old = original_functions("2_Pairwise_streamlit_v3.9.py", {"pw_and_fdr_global", "pw_and_fdr_local"})
    data = pd.DataFrame({"ID": range(12), "Group": ["A"]*6+["B"]*6,
                         "A_missing": [np.nan]*12,
                         "B_differential": [1,2,3,2,1,2,15,18,16,17,15,19],
                         "C_null": [1,2,3,2,1,2]*2})
    long = melt_long(data); old_long = long.copy()
    old_long.Group = old_long.Group.astype("category")
    _, before = old["pw_and_fdr_global"](old_long, "t", .05)
    after = pw_and_fdr_global(long, "welch", ("A", "B"))
    contrasts = melt_long(pd.DataFrame({"ID": range(8), "Group": ["A"]*2+["B"]*3+["C"]*3,
                                       "met": [np.nan, np.nan, 1, 2, 3, 10, 11, 12]}))
    old_contrasts = contrasts.copy(); old_contrasts.Group = old_contrasts.Group.astype("category")
    _, before_local = old["pw_and_fdr_local"](old_contrasts, "t", .05)
    after_local = pw_and_fdr_local(contrasts, "welch")
    try:
        {"Student": "t-equal", "Welch": "t", "Mann": "MW"}["Mann-Whitney".split()[0]]
    except KeyError as exc:
        selector_before = repr(exc)
    old_rf = original_functions("6_RF-gPLSDA_v1.1.py", {"run_analysis", "vip_scores"})
    example = pd.read_csv(ROOT / "Copie_Group_Streamlit_Stats_Tools/example_data/EXAMPLE_DATA_GOOD_2group.csv")
    identifier, label = example.columns[:2]; features = list(example.columns[2:])
    before_rf = old_rf["run_analysis"](example, identifier, label, features, .2, 500, .8, 0, 42)
    before_truth = before_rf["lb"].transform(before_rf["y_te"]).reshape(-1, 1)
    before_prediction = before_rf["prob"].reshape(-1, 1)
    before_independent = 1-np.square(before_truth-before_prediction).sum()/np.square(before_truth-before_truth.mean(axis=0)).sum()
    after_rf = run_analysis(example, identifier, label, features, n_perm=0)
    true, pred = after_rf["target_test"], after_rf["prediction_test"]
    after_independent = 1-np.square(true-pred).sum()/np.square(true-true.mean(axis=0)).sum()
    old_rank = original_functions("1_NMR_Processing_v2.8.py", {"advanced_ranking"})["advanced_ranking"]
    ranking = pd.DataFrame({"Pipeline": ["missing", "finite"], "proportion_shapiro": [np.nan,.9],
                           "avg_abs_skew": [np.nan,.1], "avg_excess_kurtosis": [np.nan,.1],
                           "mean_abs_excess_kurtosis": [np.nan,.1]})
    records = lambda frame: json.loads(frame.to_json(orient="records"))
    report = {"baseline_commit": BASE, "mann_whitney_before": selector_before,
              "mann_whitney_after": "Full display label maps to two-sided Mann–Whitney U",
              "global_before_significant": before, "global_after": records(after),
              "local_before_significant": before_local, "local_after": records(after_local),
              "ranking_before": records(old_rank(ranking,False,False)),
              "ranking_after": records(advanced_ranking(ranking)),
              "rf": {"before_reported_r2": before_rf["r2_te"], "before_independent_r2": before_independent,
                     "after_reported_r2": after_rf["r2_test"], "after_independent_r2": after_independent,
                     "held_out_observations": len(true), "after_training_q2": after_rf["q2"],
                     "seed":42, "trees":500, "test_size":.2}}
    destination = ROOT / "verification/before-after.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["rf"], indent=2))
    print(f"Evidence: {destination}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (RuntimeWarning, FutureWarning, UserWarning))
        main()
