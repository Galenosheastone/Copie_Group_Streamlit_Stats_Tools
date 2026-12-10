# Copié Lab • Streamlit Metabolomics Stats Toolbox

A browser-based toolbox for preprocessing and statistical analysis of wide-format
¹H-NMR metabolomics data. The app lives in the inner
`Copie_Group_Streamlit_Stats_Tools/` directory.

## Install and launch

The hash-pinned runtime dependencies target **Python 3.12 on Linux x86_64**.
XGBoost needs the OS OpenMP runtime (`libgomp1` on Debian/Ubuntu).

```bash
git clone https://github.com/Galenosheastone/Copie_Group_Streamlit_Stats_Tools.git
cd Copie_Group_Streamlit_Stats_Tools
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r Copie_Group_Streamlit_Stats_Tools/requirements.txt
cd Copie_Group_Streamlit_Stats_Tools
streamlit run app.py
```

There are no separate `main.py`, processing, PCA or PLS command-line apps. Docker
packaging and migration to Montana State University's Snowcrest server are
separate tasks. For development on other platforms, resolve `requirements.in`
in an isolated environment; the Linux lock is not a cross-platform lock.
XGBoost also needs OpenMP on macOS (typically `brew install libomp`).

## Data and tools

CSV columns are sample ID, group/class, then numeric metabolites. Model pages
allow column selection. Grouped PLS analyses require an explicit biological-unit
column, excluded from predictors.

| Tool | Implemented behavior |
| --- | --- |
| Processing v2.8 | Minimum/divisor, half-minimum or k-NN imputation; sum, median or PQN normalization; natural/generalized log; centering, autoscaling, Pareto or range scaling; descriptive normality ranking and before/after plots |
| Pairwise v3.9 | Student, Welch or two-sided Mann–Whitney U; global BH across metabolites for a selected pair; separate within-metabolite BH across contrasts; adjusted-value annotations and downloads |
| PCA v2.3 | Visible input-exclusion audit; centered PCA without additional normalization/scaling; 2-D/3-D scores, loadings, biplots and downloads |
| PLS-DA v3.1 | Nominal class responses; nested component tuning; predictive Q² permutations; VIP, scores, confusion matrix and ROC outputs |
| ANOVA v2.3 | Omnibus BH across metabolites; explicitly unadjusted exploratory Student t-tests; clustered heatmap and boxplots |
| RF-gPLSDA v1.1 | RF selection followed by PLS-DA; selection repeated inside validation; independent holdout metrics and observed-model scores |
| UMAP v2.0 | 2-D/3-D embeddings, direct feature-to-axis correlations, group-classifier SHAP explanations, in-memory PNG/HTML/CSV/ZIP downloads |

An **80% detection filter is not implemented**. There is no dedicated outlier-QC
module, volcano plot or sparse-penalized PLS. Processing treats zeros as missing;
that is a preprocessing assumption, not a detection-frequency filter.

The Example Data page supplies:

| File | Samples | Groups | Features |
| --- | ---: | ---: | ---: |
| `EXAMPLE_DATA_GOOD_2group.csv` | 24 | 2 | 59 |
| `EXAMPLE_DATA_GOOD_USE.csv` | 50 | 4 | 59 |

## Statistical interpretation

**Pairwise:** global BH contains one eligible hypothesis per metabolite for the
selected pair. Uploads with additional groups require explicit pair selection.
Within-metabolite BH instead treats each metabolite's group contrasts as a
separate family; it does not control FDR across metabolites. Untestable values
remain missing. Tables, counts and annotations use the same named results.
Stars use fixed thresholds .05/.01/.001/.0001; submitted α controls membership
in the significant-metabolite overview.

**ANOVA:** BH applies across omnibus tests. Follow-ups are raw, two-sided,
equal-variance Student t-tests and are exploratory. Omnibus screening does not
provide FDR control for those contrasts. Pairwise and ANOVA tests assume
independent observations; Student and ANOVA also assume equal group variances.

**PLS validation:** both model pages retain an outer holdout. Binary responses
use one 0/1 column; nominal multiclass responses use one-hot columns. Fitted
training R² and held-out R² compare predictions against true responses, using
each evaluated set's mean and variance-weighted response aggregation.

Training predictive Q² is `1 − prediction SSE / reference SSE` from out-of-fold
predictions. The reference is each fold's training response mean. Sums pool
biological units and response columns, rather than averaging fold R² values.
RF selection and scaling are refitted in each fold. Ordinary PLS component
tuning is nested inside the validation folds. Seeded permutations shuffle
training labels and repeat that workflow, comparing shuffled Q² with observed
Q² using `(exceedances + 1) / (permutations + 1)`. The outer holdout is excluded
from tuning and permutation inference. Small counts give coarse p-values; zero
iterations explicitly skips inference.

For repeated measurements, select **Grouped biological units** and the actual
unit column. Each unit must have one class. Units remain together in every
split, and permutations move whole-unit labels. Continuous predictions are
averaged per unit before scoring, so validation weights units equally; fitting
still uses individual measurements. Units must be independent and exchangeable
under the permutation null. A unique sample ID does not establish biological
independence. Paired conditions, longitudinal outcomes and constrained
randomization need a different validation scheme.

Validation covers transformations fitted inside the model workflow. It cannot
validate filtering, imputation, normalization, batch correction or selection
performed before upload, including processing on this app's separate page.
Normality ranking is descriptive, not validated model selection. Missing
metrics receive worst-place penalties; universally unavailable metrics are
disclosed and omitted; pipelines without usable metrics receive no rank.

## State, caching and exports

Model fitting, tuning and permutations require submission. Colors, score
regions and VIP display thresholds reuse the fit. Processing results survive
plot-control changes. Changed analysis inputs require a new run.

Expensive data caches have a one-hour lifetime and at most ten entries per
function. Keys include contents and relevant parameters, including both UMAP
sliders. Model results are session-local. Figures are closed after rendering
and export. UMAP writes no shared `plots/` or `csv/` directories. Downloads are
created in memory. Optional static 3-D rendering runs in a separate process
with a 30-second limit and cleanup; interactive HTML remains available if
Kaleido/Chrome is unavailable or rendering fails.

The app directory can be read-only. Python, Numba, Matplotlib and browser caches
need writable temporary storage; configure `PYTHONDONTWRITEBYTECODE=1`,
`MPLCONFIGDIR`, `NUMBA_CACHE_DIR` and `XDG_CACHE_HOME` for that setup. This is not
a Snowcrest deployment configuration.

## Verification and dependency maintenance

From the repository root in an activated Python 3.12 environment:

```bash
python -m pip install --require-hashes -r requirements-test.txt
python -m pip check
python -m pytest -q --ignore=tests/test_browser.py
python tools/check_baseline.py
```

The test lock includes optional Kaleido and browser tooling. Install Chromium
with `python -m playwright install --with-deps chromium`, or set
`COPIE_BROWSER_EXECUTABLE` to an existing Chrome/Chromium executable.

```bash
COPIE_BROWSER_TESTS=1 python -m pytest -q tests/test_browser.py
python tools/verify_release.py
```

Run browser tests as an ordinary user: they verify that writes to the copied
application directory are denied. They exercise both datasets, downloads and
two independent sessions uploading different contents under the same filename.
Full verification requires Linux x86_64/Python 3.12 and fails certification on
missing dependencies, failed tests or skipped checks. `--allow-incomplete`
records available checks without certifying the release. JSON evidence under
`verification/` records tested source and dependency-lock hashes.

Regenerate locks on Linux/Python 3.12, then rerun verification:

```bash
python -m piptools compile --allow-unsafe --generate-hashes --output-file=Copie_Group_Streamlit_Stats_Tools/requirements.txt Copie_Group_Streamlit_Stats_Tools/requirements.in
python -m piptools compile --allow-unsafe --generate-hashes --constraint=Copie_Group_Streamlit_Stats_Tools/requirements.txt --output-file=requirements-test.txt requirements-test.in
python -m pip install --require-hashes -r requirements-test.txt
python -m pip check
python tools/verify_release.py
```

## Contact

Galen O'Shea-Stone · [galenoshea@gmail.com](mailto:galenoshea@gmail.com) ·
[Galenosheastone on GitHub](https://github.com/Galenosheastone)



