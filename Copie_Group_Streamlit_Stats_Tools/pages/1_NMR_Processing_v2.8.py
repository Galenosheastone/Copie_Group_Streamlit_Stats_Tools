#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  4 16:13:13 2025
Updated on May 22 2025 – adds plain-text summary of best transformations
Updated on Jun 16 2026 – v2.7:
    * Proper Mardia multivariate-skewness test (replaces incorrect flattened skew)
    * Configurable imputation (min/divisor, half-min, k-NN) – divisor exposed
    * Adds PQN (Probabilistic Quotient Normalization)
    * Adds generalized-log (glog) variance-stabilizing transform
    * Documents rank-aggregation weighting and normality caveats in the UI
@author: Galen O'Shea-Stone
"""

import streamlit as st
st.set_page_config(page_title="Streamlit_NMR_Processing_v2.7_cached", layout="wide")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import random
import hashlib
import io
from copie_stats.preprocessing import (sanitize_label, impute_missing, pqn_normalize, apply_transformations,
    mardia_skewness, compute_normality_metrics, advanced_ranking)

# -------------------------------------------------------------------------
# HELPER – keep filename tags tidy
# -------------------------------------------------------------------------

st.title("Copié Lab NMR Metabolomics Data Processing Streamlit App")
st.write("""
This app helps you:
1. Upload and preprocess metabolomics data
2. Systematically compare transformations
3. Choose the “best” transformation pipeline(s)
4. Apply a single transformation pipeline and download the result
""")

########################
# CACHED UTILITY FUNCS #
########################

@st.cache_data(show_spinner=False, ttl=3600, max_entries=10)
def load_and_clean(content):
    df = pd.read_csv(io.BytesIO(content))
    df.replace('ND', np.nan, inplace=True)
    def to_numeric_if_possible(col):
        try:
            return pd.to_numeric(col)
        except (ValueError, TypeError):
            return col
    return df.apply(to_numeric_if_possible)

@st.cache_data(show_spinner=False, ttl=3600, max_entries=10)
def original_imputed(data: pd.DataFrame, numeric_columns, impute_method, impute_divisor, n_neighbors):
    return impute_missing(data, numeric_columns, impute_method, impute_divisor, n_neighbors)

@st.cache_data(show_spinner=False, ttl=3600, max_entries=10)
def cached_transform(data, numeric_columns, impute_method, impute_divisor, n_neighbors,
                     normalization_method, log_method, scaling_method):
    return apply_transformations(data, numeric_columns, impute_method, impute_divisor,
                                 n_neighbors, normalization_method, log_method, scaling_method)

@st.cache_data(show_spinner=False, ttl=3600, max_entries=10)
def cached_compute_metrics(processed_df, numeric_columns, do_mardia, do_anderson):
    return compute_normality_metrics(processed_df, numeric_columns, do_mardia, do_anderson)

#########################
# STREAMLIT APP LAYOUT  #
#########################

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
if not uploaded_file:
    st.info("⬆️  Upload a CSV to get started.")
    st.stop()

data = load_and_clean(uploaded_file.getvalue())
data_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
st.write("### Uploaded Data (Preview)")
st.dataframe(data.head())

metadata_cols = st.number_input(
    "Number of *metadata* (non-numeric) leading columns:",
    min_value=0,
    max_value=len(data.columns) - 1,
    value=2
)
numeric_columns = list(data.columns[metadata_cols:])

# --- 0) Missing-value imputation (shared by both sections) --- #
st.write("## Missing-Value Imputation")
st.caption(
    "Zeros are treated as missing. Constant fills (min/divisor, half-min) assume "
    "values are missing because they fall below the detection limit, but they put "
    "a spike at one value that can bias the normality metrics below. k-NN avoids "
    "the spike but assumes missing-at-random."
)
imp_c1, imp_c2, imp_c3 = st.columns(3)
with imp_c1:
    impute_method = st.selectbox(
        "Imputation method",
        ["Minimum / divisor", "Half-minimum", "k-NN"],
        index=0
    )
with imp_c2:
    impute_divisor = st.number_input(
        "Divisor (Minimum / divisor only)",
        min_value=1.0, max_value=100.0, value=5.0, step=1.0
    )
with imp_c3:
    n_neighbors = st.number_input(
        "k (k-NN only)", min_value=1, max_value=50, value=5, step=1
    )

# --- 1) Systematic Comparison --- #
st.write("## Systematic Comparison of Transformations")
st.caption(
    "Ranking here optimizes **univariate normality**. The Shapiro proportion is "
    "sample-size dependent (large n rejects tiny deviations; small n has little "
    "power) and no multiple-testing correction is applied — treat it as a "
    "descriptive summary, not a substitute for a fixed, pre-specified pipeline."
)
norm_opts  = ["None", "Sum", "Median", "PQN"]
log_opts   = ["None", "log", "glog"]
scale_opts = ["None", "Mean-center", "Autoscale (mean-center + unit variance)", "Pareto", "Range"]

selected_norm  = st.multiselect("Normalization", norm_opts,  default=["None", "Sum", "PQN"])
selected_log   = st.multiselect("Log transform", log_opts, default=["log", "glog"])
selected_scale = st.multiselect("Scaling", scale_opts, default=scale_opts[:3])

do_mardia   = st.checkbox("Compute Mardia's multivariate skewness?", value=False,
                          help="Requires more samples than features (n > p). In typical "
                               "metabolomics data (features >> samples) it is not estimable "
                               "and will return NaN.")
do_anderson = st.checkbox("Compute Anderson–Darling proportion?", value=False)

comparison_signature = (data_digest, metadata_cols, impute_method, impute_divisor, n_neighbors,
                        tuple(selected_norm), tuple(selected_log), tuple(selected_scale), do_mardia, do_anderson)
if st.button("Run Comparison"):
    results = []
    for n in selected_norm:
        for l in selected_log:
            for s in selected_scale:
                proc = cached_transform(data, numeric_columns, impute_method, impute_divisor,
                    n_neighbors, None if n == "None" else n, l, None if s == "None" else s)
                metrics = cached_compute_metrics(proc, numeric_columns, do_mardia, do_anderson)
                results.append({"Normalization": n, "Log": l, "Scaling": s, **metrics})
    st.session_state["nmr.comparison"] = pd.DataFrame(results)
    st.session_state["nmr.comparison_signature"] = comparison_signature
if st.session_state.get("nmr.comparison_signature") == comparison_signature:
    results_df = st.session_state["nmr.comparison"]
    if results_df.empty:
        st.info("Select at least one normalization, transform, and scaling method.")
    else:
        ranked = advanced_ranking(results_df, do_mardia, do_anderson)
        st.write("### Comparison and ranking")
        st.caption("Equal-weighted ranks: lower absolute skew and mean absolute excess kurtosis; higher Shapiro and selected Anderson–Darling passing proportions. Normality summaries are descriptive, not a validated pipeline-selection criterion. Missing values receive a rank worse than every available value.")
        if ranked.attrs.get("unavailable_metrics"):
            st.warning("Unavailable for every pipeline; omitted from ranking: " + ", ".join(ranked.attrs["unavailable_metrics"]))
        st.dataframe(ranked)
        st.download_button("Download comparison CSV", ranked.to_csv(index=False).encode(), "normality_comparison.csv", "text/csv")
        best = ranked[ranked.overall_rank == 1]
        if best.empty:
            st.info("No usable metrics: no pipeline recommendation is available.")
        else:
            st.write("#### Best-ranked transformation(s)")
            st.dataframe(best[["Normalization", "Log", "Scaling", "rank_sum"]])
        fig, ax = plt.subplots()
        try:
            sns.scatterplot(data=ranked, x="proportion_shapiro", y="avg_abs_skew",
                            hue="Normalization", style="Scaling", s=100, ax=ax)
            ax.set_title("Descriptive normality comparison")
            st.pyplot(fig)
        finally:
            plt.close(fig)

# --- 2) Single-Run Processing --- #
st.write("## Single-Run Preprocessing Options")
norm_method = st.selectbox("Normalization", norm_opts, index=0)
log_map = {
    "None":                       "None",
    "Natural log (ln)":           "log",
    "Generalized log (glog)":     "glog",
}
log_choice  = st.selectbox("Log / variance-stabilizing transform", list(log_map.keys()), index=1)
log_method  = log_map[log_choice]
scale_map   = {
    "None":       "None",
    "Mean-center": "Mean-center",
    "Autoscale":  "Autoscale (mean-center + unit variance)",
    "Pareto":     "Pareto",
    "Range":      "Range"
}
scale_choice = st.selectbox("Scaling method", list(scale_map.keys()), index=2)
scale_method = scale_map[scale_choice]

processing_signature = (data_digest, metadata_cols, impute_method, impute_divisor, n_neighbors,
                        norm_method, log_method, scale_method)
if st.button("Process Data"):
    final_norm  = None if norm_method == "None" else norm_method
    final_scale = None if scale_method == "None" else scale_method

    processed = apply_transformations(
        data, numeric_columns, impute_method, impute_divisor, n_neighbors,
        final_norm, log_method, final_scale
    )
    st.session_state["nmr.processed"] = processed
    st.session_state["nmr.original"] = original_imputed(data, numeric_columns, impute_method, impute_divisor, n_neighbors)
    st.session_state["nmr.processing_signature"] = processing_signature

if st.session_state.get("nmr.processing_signature") == processing_signature:
    processed = st.session_state["nmr.processed"]
    orig = st.session_state["nmr.original"]
    st.write("### Processed Data Preview")
    st.dataframe(processed.head())

    # Histogram comparison for a single variable
    sel_var = st.selectbox("Variable to plot", numeric_columns)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(orig[sel_var].dropna(), bins=30)
    axes[0].set_title(f"{sel_var} Before")
    axes[1].hist(processed[sel_var].dropna(), bins=30)
    axes[1].set_title(f"{sel_var} After")
    st.pyplot(fig)
    plt.close(fig)

    # Heatmap options
    heat = st.selectbox(
        "Heatmap Type",
        ["Data Matrix", "Correlation Heatmap", "Clustered Heatmap"]
    )
    mat = processed[numeric_columns].dropna(axis=1, how='all')
    if heat == "Data Matrix":
        fig, ax = plt.subplots(figsize=(10, 6))
        cax = ax.imshow(mat, aspect='auto', cmap='viridis')
        fig.colorbar(cax, ax=ax)
        ax.set_title("Data Matrix Heatmap")
        st.pyplot(fig)
        plt.close(fig)
    elif heat == "Correlation Heatmap":
        corr = processed[numeric_columns].corr()
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(corr, ax=ax, cmap='vlag', center=0, annot=(len(corr) <= 15))
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)
        plt.close(fig)
    else:
        g = sns.clustermap(mat, cmap='viridis', figsize=(10, 8))
        g.ax_heatmap.set_title("Clustered Heatmap")
        st.pyplot(g.fig)
        plt.close(g.fig)

    # Boxplots before & after
    st.write("#### Boxplots Before & After")
    cols = random.Random(42).sample(numeric_columns, min(10, len(numeric_columns)))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    sns.boxplot(data=orig[cols], ax=axes[0])
    axes[0].set_title("Before")
    axes[0].tick_params(axis='x', rotation=90)
    sns.boxplot(data=processed[cols], ax=axes[1])
    axes[1].set_title("After")
    axes[1].tick_params(axis='x', rotation=90)
    st.pyplot(fig)
    plt.close(fig)

    # Density plots before & after
    st.write("#### Density Plots Before & After")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for col in cols:
        sns.kdeplot(orig[col].dropna(), ax=axes[0], fill=True, label=col)
    axes[0].set_title("Before")
    all_b = pd.concat([orig[c].dropna() for c in cols])
    sns.kdeplot(all_b, ax=axes[0], linewidth=3, label="Overall", fill=False)
    axes[0].legend()

    for col in cols:
        sns.kdeplot(processed[col].dropna(), ax=axes[1], fill=True, label=col)
    axes[1].set_title("After")
    all_a = pd.concat([processed[c].dropna() for c in cols])
    sns.kdeplot(all_a, ax=axes[1], linewidth=3, label="Overall", fill=False)
    axes[1].legend()

    st.pyplot(fig)
    plt.close(fig)

    # Download with dynamic filename including norm/log/scale
    norm_tag  = "noNorm" if norm_method == "None" else sanitize_label(norm_method)
    log_tag   = {"None": "noLog", "log": "log", "glog": "glog"}[log_method]
    scale_tag = "noScale" if scale_choice == "None" else sanitize_label(scale_choice)
    imp_tag   = sanitize_label(impute_method) + (f"{int(impute_divisor)}" if impute_method == "Minimum / divisor" else "")
    file_name = f"processed_nmr_data_{imp_tag}_{norm_tag}_{log_tag}_{scale_tag}.csv"

    csv = processed.to_csv(index=False)
    st.download_button(
        label="Download Processed CSV",
        data=csv,
        file_name=file_name,
        mime="text/csv"
    )
