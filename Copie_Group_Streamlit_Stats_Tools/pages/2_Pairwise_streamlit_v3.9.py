#!/usr/bin/env python3
"""Pairwise tests with named hypotheses and explicitly separated BH families."""
import hashlib
import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro, probplot
from copie_stats.pairwise import (TEST_LABELS, melt_long, pw_and_fdr_global,
                                  pw_and_fdr_local, annotate_axis)

st.set_page_config(page_title="Metabolomics pair-wise tests & diagnostics", layout="wide")
st.title("🧪 Metabolomics pair-wise tests & diagnostics")
st.caption("Independent observations are assumed. All tests are two-sided; at least two finite observations per group are required.")

@st.cache_data(ttl=3600, max_entries=10, show_spinner="Running pairwise tests…")
def analyse(content, test, pair):
    long = melt_long(pd.read_csv(io.BytesIO(content)))
    return long, pw_and_fdr_global(long, test, pair), pw_and_fdr_local(long, test)


def boxplot(ax, long, metabolite, groups, palette, results, fs):
    sub = long[long.Metabolite == metabolite]
    sub = sub[np.isfinite(sub.Level.to_numpy(dtype=float))]
    if sub.empty:
        ax.text(.5, .5, "No finite observations; comparisons are untestable.",
                transform=ax.transAxes, ha="center", va="center", wrap=True)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_title(str(metabolite), fontsize=fs)
        return
    sns.boxplot(data=sub, x="Group", y="Level", order=groups, hue="Group",
                hue_order=groups, palette=palette, legend=False, ax=ax)
    sns.stripplot(data=sub, x="Group", y="Level", order=groups, color="black", ax=ax, size=4)
    annotate_axis(ax, results, metabolite, groups)
    ax.set_title(str(metabolite), fontsize=fs)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=15)


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


upload = st.file_uploader("Upload CSV", type="csv", key="pairwise.upload")
if upload is None:
    st.info("Upload a CSV to begin.")
    st.stop()
content = upload.getvalue()
try:
    preview = pd.read_csv(io.BytesIO(content))
    long_preview = melt_long(preview)
    available = list(pd.unique(long_preview.Group))
except (ValueError, pd.errors.ParserError) as exc:
    st.error(str(exc)); st.stop()
if len(available) < 2:
    st.error("At least two groups are required."); st.stop()
with st.form("pairwise.analysis"):
    label = st.selectbox("Statistical test", list(TEST_LABELS), index=1)
    pair = st.multiselect("Pair for global BH across metabolites", available,
                          default=available if len(available) == 2 else [], max_selections=2)
    alpha = st.number_input("BH-adjusted significance threshold α", .001, 1., .05, .01)
    run = st.form_submit_button("Run analysis")
signature = (hashlib.sha256(content).hexdigest(), label, tuple(pair), alpha)
if run:
    if len(pair) != 2:
        st.error("Select exactly two groups for the global analysis."); st.stop()
    st.session_state["pairwise.result"] = analyse(content, TEST_LABELS[label], tuple(pair))
    st.session_state["pairwise.signature"] = signature
if st.session_state.get("pairwise.signature") != signature:
    st.info("Submit the current data and analysis settings to show results."); st.stop()
long, global_results, local_results = st.session_state["pairwise.result"]
global_sig = global_results.loc[global_results["BH-adjusted p-value"] < alpha, "Metabolite"].tolist()
st.subheader(f"Global BH: {len(global_sig)} significant metabolites (adjusted p < {alpha})")
st.caption(f"Family: one test per eligible metabolite for {pair[0]} vs {pair[1]}. "
           f"{global_results['Raw p-value'].notna().sum()} testable hypotheses. Missing entries are untestable.")
st.dataframe(global_results, hide_index=True)
st.download_button("Download global results CSV", global_results.to_csv(index=False).encode(), "pairwise_global_bh.csv", "text/csv")
with st.expander("Exploratory within-metabolite adjustment across all group contrasts"):
    st.caption("Each metabolite has a separate BH family containing its eligible group contrasts. These values do not control FDR across metabolites.")
    st.dataframe(local_results, hide_index=True)
    st.download_button("Download within-metabolite results CSV", local_results.to_csv(index=False).encode(), "pairwise_within_metabolite_bh.csv", "text/csv")

fs = st.sidebar.slider("Font size", 8, 24, 12)
order = st.sidebar.multiselect("Group order (select all groups)", available, default=available)
if len(order) != len(available) or set(order) != set(available):
    st.sidebar.warning("Select every group once. Original order is shown.")
    order = available
base = sns.color_palette("tab10", len(order)).as_hex()
palette = {g: st.sidebar.color_picker(str(g), base[i], key=f"pairwise.color.{g}") for i, g in enumerate(order)}
selected_order = [g for g in order if g in pair]
family = st.radio("Plot annotation family", ["Global BH (selected pair)", "Within-metabolite BH (all contrasts)"])
results = global_results if family.startswith("Global") else local_results
plot_groups = selected_order if family.startswith("Global") else order
significant = results.loc[results["BH-adjusted p-value"] < alpha, "Metabolite"].unique().tolist()
st.subheader(f"{family}: {len(significant)} significant metabolites")
st.caption(f"Both plot views use {family}. * ≤ .05; ** ≤ .01; *** ≤ .001; **** ≤ .0001. "
           "Stars use these fixed thresholds; the selected α controls the significant-metabolite count.")
if significant:
    cols = st.sidebar.number_input("Overview columns", 1, len(significant), min(4, len(significant)))
    rows = math.ceil(len(significant)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5*cols, 4.5*rows), squeeze=False)
    try:
        for ax, metabolite in zip(axes.flat, significant):
            boxplot(ax, long[long.Group.isin(plot_groups)], metabolite, plot_groups, palette, results, fs)
        for ax in list(axes.flat)[len(significant):]:
            ax.axis("off")
        fig.tight_layout()
        png = png_bytes(fig)
        st.image(png)
        st.download_button("Download overview PNG", png, "overview_bh.png", "image/png")
    finally:
        plt.close(fig)
else:
    st.info("No metabolites pass the selected family's BH threshold.")

metabolite = st.selectbox("Single-metabolite view", sorted(long.Metabolite.unique()))
fig, ax = plt.subplots(figsize=(6, 5))
try:
    boxplot(ax, long[long.Group.isin(plot_groups)], metabolite, plot_groups, palette, results, fs)
    st.pyplot(fig)
    st.caption(f"Stars use {family}. * ≤ .05; ** ≤ .01; *** ≤ .001; **** ≤ .0001. Untestable comparisons have no stars.")
    st.download_button("Download single-metabolite PNG", png_bytes(fig), "single_metabolite_bh.png", "image/png")
finally:
    plt.close(fig)

with st.expander("Normality diagnostics for selected pair"):
    recs = []
    for met, sub in long[long.Group.isin(pair)].groupby("Metabolite", observed=True):
        for g in pair:
            vals = sub.loc[sub.Group == g, "Level"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            p = shapiro(vals).pvalue if len(vals) >= 3 and np.ptp(vals) > 0 else np.nan
            recs.append({"Metabolite": met, "Group": g, "Raw Shapiro p-value": p})
    st.dataframe(pd.DataFrame(recs))
    st.caption("Shapiro values are unadjusted descriptive diagnostics and do not automatically choose the statistical test.")
    for g in pair:
        vals = long.loc[(long.Metabolite == metabolite) & (long.Group == g), "Level"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 2:
            st.info(f"{g}: too few finite observations for distribution diagnostics."); continue
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        try:
            axes[0].hist(vals)
            probplot(vals, plot=axes[1])
            fig.suptitle(f"{metabolite} — {g}")
            st.pyplot(fig)
        finally:
            plt.close(fig)
