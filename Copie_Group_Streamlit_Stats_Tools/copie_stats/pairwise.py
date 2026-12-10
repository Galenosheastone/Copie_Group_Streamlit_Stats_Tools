"""Named hypotheses, explicit testing families, and precomputed annotations."""
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests

TEST_LABELS = {
    "Student t-test (equal var)": "student",
    "Welch t-test (unequal var)": "welch",
    "Mann-Whitney": "mannwhitney",
}
RESULT_COLUMNS = ["Metabolite", "Group 1", "Group 2", "n1", "n2",
                  "Raw p-value", "BH-adjusted p-value", "Status", "Family"]


def bh_adjust(raw: pd.Series) -> pd.Series:
    """BH step-up adjustment, preserving index, order, and untestable entries.

    Invalid/nonfinite values do not contribute to the family size. Positions are
    retained through filtering, including when the family has no testable values.
    """
    values = raw.to_numpy(dtype=float)
    valid = np.isfinite(values) & (values >= 0) & (values <= 1)
    adjusted = np.full(len(raw), np.nan)
    positions = np.flatnonzero(valid)
    if positions.size:
        adjusted[positions] = multipletests(values[positions], method="fdr_bh")[1]
    return pd.Series(adjusted, index=raw.index, name="BH-adjusted p-value")


def test_pair(x, y, test):
    if test not in TEST_LABELS.values():
        raise ValueError(f"Unknown statistical test: {test}")
    x, y = (np.asarray(v, dtype=float) for v in (x, y))
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if min(len(x), len(y)) < 2:
        return np.nan, len(x), len(y), "Fewer than two finite observations in a group"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = (mannwhitneyu(x, y, alternative="two-sided").pvalue
             if test == "mannwhitney" else
             ttest_ind(x, y, equal_var=(test == "student"), alternative="two-sided").pvalue)
    if not np.isfinite(p):
        return np.nan, len(x), len(y), "Test returned a nonfinite p-value"
    return float(p), len(x), len(y), "Testable"


def melt_long(frame):
    if frame.shape[1] < 3 or frame.columns.duplicated().any():
        raise ValueError("CSV needs distinct ID, group, and at least one metabolite column.")
    if frame.iloc[:, :2].isna().any().any():
        raise ValueError("Sample identifiers and group labels must not be missing.")
    frame = frame.copy()
    frame.iloc[:, 1] = frame.iloc[:, 1].astype(str)
    long = frame.melt(id_vars=list(frame.columns[:2]), var_name="Metabolite", value_name="Level")
    long.rename(columns={frame.columns[0]: "ID", frame.columns[1]: "Group"}, inplace=True)
    long["Level"] = pd.to_numeric(long["Level"], errors="coerce")
    return long


def _records(long, pairs, test):
    rows = []
    for metabolite, sub in long.groupby("Metabolite", sort=True, observed=True):
        for a, b in pairs:
            p, n1, n2, status = test_pair(sub.loc[sub.Group == a, "Level"],
                                        sub.loc[sub.Group == b, "Level"], test)
            rows.append({"Metabolite": metabolite, "Group 1": a, "Group 2": b,
                         "Raw p-value": p, "n1": n1, "n2": n2, "Status": status})
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def pw_and_fdr_global(long, test, pair):
    """One hypothesis per eligible metabolite for exactly one selected pair."""
    if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(long.Group):
        raise ValueError("Select two distinct groups present in this upload.")
    result = _records(long, [tuple(pair)], test)
    result["BH-adjusted p-value"] = bh_adjust(result["Raw p-value"])
    result["Family"] = "Across metabolites for selected pair"
    return result


def pw_and_fdr_local(long, test):
    """Separate family of all group contrasts within each metabolite."""
    pairs = list(combinations(pd.unique(long.Group), 2))
    result = _records(long, pairs, test)
    for _, indices in result.groupby("Metabolite", observed=True).groups.items():
        result.loc[indices, "BH-adjusted p-value"] = bh_adjust(result.loc[indices, "Raw p-value"])
    result["Family"] = "Across group contrasts within each metabolite"
    return result


def significance_stars(p):
    if not np.isfinite(p):
        return "untestable"
    for threshold, stars in [(1e-4, "****"), (1e-3, "***"), (0.01, "**"), (0.05, "*")]:
        if p <= threshold:
            return stars
    return "ns"


def annotation_records(results, metabolite, value="BH-adjusted p-value"):
    """The single source of annotation values for overview and individual plots."""
    selected = results[results.Metabolite == metabolite]
    return [((r["Group 1"], r["Group 2"]), float(r[value]), significance_stars(r[value]))
            for r in selected.to_dict("records") if np.isfinite(r[value])]


def annotate_axis(ax, results, metabolite, groups, value="BH-adjusted p-value"):
    """Draw already-computed significance; never rerun a test in plotting code."""
    records = annotation_records(results, metabolite, value)
    low, high = ax.get_ylim()
    step = max(high - low, 1e-6) * .12
    for i, (pair, p, stars) in enumerate(records):
        x1, x2 = sorted(groups.index(g) for g in pair)
        height = high + i * step
        ax.plot([x1, x1, x2, x2], [height, height + step/3, height + step/3, height], color="black", lw=1)
        ax.text((x1+x2)/2, height + step/3, stars, ha="center", va="bottom")
    if records:
        ax.set_ylim(low, high + (len(records)+1) * step)
    return records
