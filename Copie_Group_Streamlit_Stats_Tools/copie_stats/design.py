"""Explicit biological units and exchangeability rules (no model/UI imports)."""
import numpy as np
import pandas as pd

DESIGNS = {"Independent samples": "independent", "Grouped biological units": "grouped"}
ASSUMPTIONS = {
    "independent": "Rows must represent independent biological observations. Unique sample IDs alone do not establish independence. Labels are assumed exchangeable between training observations under the null.",
    "grouped": "Biological units are independent; each unit has one class. Units stay together in every split. Under the null, whole-unit class labels must be exchangeable between units. Validation averages predictions within each unit and gives each unit equal weight. Paired conditions, longitudinal outcomes, and constrained randomization require a different validation scheme.",
}
PREPROCESSING_DISCLOSURE = (
    "Validation refits the app's feature selector (RF page), standardization, PLS model, "
    "and component tuning (PLS page) inside resampling. It cannot validate filtering, "
    "imputation, normalization, batch correction, or feature selection performed before "
    "upload, including preprocessing performed on this toolbox's separate processing page."
)


def validate_design(labels, units=None, design="independent"):
    y = np.asarray(labels)
    if design not in DESIGNS.values():
        raise ValueError("Unknown experimental design.")
    if pd.isna(y).any() or len(pd.unique(y)) < 2:
        raise ValueError("At least two nonmissing classes are required.")
    if design == "independent":
        return np.arange(len(y))
    if units is None or len(units) != len(y) or pd.isna(units).any():
        raise ValueError("Select a biological-unit column with a nonmissing value for every row.")
    units = np.asarray(units)
    invalid = []
    for unit in pd.unique(units):
        values = y[units == unit]
        if len(set(values)) != 1:
            invalid.append(str(unit))
    if invalid:
        raise ValueError(f"Design requires one class per unit. Invalid units: {', '.join(invalid[:30])}" +
                         (f" (and {len(invalid)-30} more)" if len(invalid) > 30 else ""))
    return units


def permute_labels(y, units, design, rng):
    y, units = np.asarray(y), np.asarray(units)
    validate_design(y, units, design)
    if design == "independent":
        return rng.permutation(y)
    result = y.copy()
    unique = pd.unique(units)
    unit_labels = np.array([y[units == u][0] for u in unique])
    shuffled = rng.permutation(unit_labels)
    for unit, label in zip(unique, shuffled):
        result[units == unit] = label
    return result


def aggregate_units(values, units):
    """Average repeated predictions; unique units retain first-observed order."""
    values, units = np.asarray(values, dtype=float), np.asarray(units)
    return np.asarray([values[units == u].mean(axis=0) for u in pd.unique(units)])


def q2_from_predictions(target, prediction, baseline):
    """Pooled SSE across observations and response columns; fold-training null."""
    target, prediction, baseline = [np.asarray(x, dtype=float) for x in (target, prediction, baseline)]
    if target.shape != prediction.shape or target.shape != baseline.shape:
        raise ValueError("Response, prediction and baseline shapes must match.")
    denominator = np.square(target-baseline).sum()
    if denominator <= 0 or not all(np.isfinite(a).all() for a in (target,prediction,baseline)):
        return np.nan
    return float(1 - np.square(target-prediction).sum()/denominator)


def permutation_pvalue(observed, shuffled):
    values = np.asarray(shuffled, dtype=float)
    if not len(values):
        return np.nan
    if not np.isfinite(observed) or not np.isfinite(values).all():
        raise ValueError("Permutation inference requires finite observed and shuffled statistics.")
    return float((np.count_nonzero(values >= observed)+1)/(len(values)+1))
