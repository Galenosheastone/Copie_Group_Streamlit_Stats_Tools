"""Preprocessing and descriptive normality metrics independent of Streamlit."""
import numpy as np
import pandas as pd
import scipy.stats as stats

def sanitize_label(label: str) -> str:
    return (
        str(label)
        .replace(" ", "")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "")
        .lower()
    )


def impute_missing(
    data: pd.DataFrame,
    numeric_columns,
    method: str = "Minimum / divisor",
    divisor: float = 5.0,
    n_neighbors: int = 5,
) -> pd.DataFrame:
    """Impute missing values (and zeros, treated as missing).

    Methods
    -------
    "Minimum / divisor" : per-feature (min positive value) / divisor.
        Left-censored / below-detection assumption. divisor=2 -> half-min.
    "Half-minimum"      : per-feature (min positive value) / 2.
    "k-NN"              : k-nearest-neighbour imputation across samples.

    NOTE: the constant fill methods replace every missing value in a feature
    with the SAME number, which creates a spike in that feature's distribution
    and therefore influences the downstream normality metrics. k-NN avoids the
    spike but assumes the data are missing-at-random rather than below-LOD.
    """
    df = data.copy()
    block = df[numeric_columns].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)

    if method == "k-NN":
        from sklearn.impute import KNNImputer
        imputer = KNNImputer(n_neighbors=n_neighbors, keep_empty_features=True)
        imputed = imputer.fit_transform(block)
        df[numeric_columns] = pd.DataFrame(imputed, columns=numeric_columns, index=df.index)
        return df

    div = 2.0 if method == "Half-minimum" else float(divisor)
    fill = block.min(skipna=True) / div
    for col in numeric_columns:
        fv = fill[col]
        df[col] = block[col].fillna(fv) if pd.notna(fv) else block[col]
    return df


def pqn_normalize(df_block: pd.DataFrame) -> pd.DataFrame:
    """Probabilistic Quotient Normalization (Dieterle et al. 2006).

    1) total-area normalize each sample,
    2) build a reference spectrum = median across samples,
    3) per-sample dilution factor = median of (sample / reference) quotients,
    4) divide each sample by its dilution factor.
    Generally preferred over total-sum/median for dilution effects in NMR.
    """
    X = df_block.astype(float)
    totals = X.sum(axis=1).replace(0, np.nan)
    X_tn = X.div(totals, axis=0)                 # integral normalization
    ref = X_tn.median(axis=0).replace(0, np.nan)  # reference spectrum
    quotients = X_tn.div(ref, axis=1)
    dilution = quotients.median(axis=1).replace(0, np.nan)
    return X_tn.div(dilution, axis=0)


def apply_transformations(
    data: pd.DataFrame,
    numeric_columns,
    impute_method: str,
    impute_divisor: float,
    n_neighbors: int,
    normalization_method,           # None | "Sum" | "Median" | "PQN"
    log_method,                     # "None" | "log" | "glog"
    scaling_method,                 # None | "Mean-center" | "Autoscale..." | "Pareto" | "Range"
) -> pd.DataFrame:
    # 1) Imputation
    df = impute_missing(data, numeric_columns, impute_method, impute_divisor, n_neighbors)

    # 2) Sample-wise normalization
    if normalization_method == "Sum":
        rs = df[numeric_columns].sum(axis=1).replace(0, np.nan)
        df[numeric_columns] = df[numeric_columns].div(rs, axis=0)
    elif normalization_method == "Median":
        rm = df[numeric_columns].median(axis=1).replace(0, np.nan)
        df[numeric_columns] = df[numeric_columns].div(rm, axis=0)
    elif normalization_method == "PQN":
        df[numeric_columns] = pqn_normalize(df[numeric_columns])

    # 3) Log / variance-stabilizing transform
    if log_method == "log":
        df[numeric_columns] = np.log(df[numeric_columns])
    elif log_method == "glog":
        block = df[numeric_columns]
        pos = block.values[np.isfinite(block.values) & (block.values > 0)]
        lam = float(np.nanmin(pos)) ** 2 if pos.size else 1e-8
        # generalized log: ln(x + sqrt(x^2 + lambda)); stabilizes low-end variance
        df[numeric_columns] = np.log(block + np.sqrt(block ** 2 + lam))

    # 4) Column-wise scaling
    for col in numeric_columns:
        col_data = df[col]
        if scaling_method == "Mean-center":
            df[col] = col_data - col_data.mean()
        elif scaling_method == "Autoscale (mean-center + unit variance)":
            std = col_data.std()
            df[col] = (col_data - col_data.mean()) / std if std else (col_data - col_data.mean())
        elif scaling_method == "Pareto":
            std = col_data.std()
            df[col] = (col_data - col_data.mean()) / np.sqrt(std) if std else (col_data - col_data.mean())
        elif scaling_method == "Range":
            rng = col_data.max() - col_data.min()
            df[col] = (col_data - col_data.min()) / rng if rng else 0
    return df


def mardia_skewness(X: np.ndarray):
    """Proper Mardia multivariate skewness b1,p and its chi-square p-value.

    b1,p = (1/n^2) * sum_i sum_j [ (x_i - xbar)' S^-1 (x_j - xbar) ]^3
    Test stat (n/6)*b1,p ~ chi2 with df = p(p+1)(p+2)/6 under multivariate normality.
    Returns (b1p, p_value). Requires n > p (covariance must be invertible);
    in typical metabolomics data (features >> samples) this is NOT estimable and
    the function returns (nan, nan).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n <= p + 1:
        return np.nan, np.nan
    Xc = X - X.mean(axis=0)
    S = np.atleast_2d(np.cov(Xc, rowvar=False))
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    D = Xc @ S_inv @ Xc.T            # n x n Mahalanobis-type inner products
    b1p = float((D ** 3).sum() / (n ** 2))
    dof = p * (p + 1) * (p + 2) / 6.0
    chi_stat = (n / 6.0) * b1p
    p_value = float(stats.chi2.sf(chi_stat, dof))
    return b1p, p_value


def compute_normality_metrics(processed_data,numeric_columns,do_mardia=False,do_anderson=False):
    skew,kurt,shapiro_p,ad_pass = [],[],[],[]
    for name in numeric_columns:
        values = pd.to_numeric(processed_data[name],errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values)<4 or np.ptp(values)==0:
            continue
        skew.append(abs(stats.skew(values)))
        kurt.append(stats.kurtosis(values,fisher=True))
        shapiro_p.append(stats.shapiro(values).pvalue)
        if do_anderson:
            result=stats.anderson(values,dist="norm",method="interpolate")
            ad_pass.append(float(result.pvalue > .05) if np.isfinite(result.pvalue) else np.nan)
    def average(values):
        values=np.asarray(values,dtype=float); values=values[np.isfinite(values)]
        return float(values.mean()) if len(values) else np.nan
    mardia=np.nan
    if do_mardia:
        complete=processed_data[numeric_columns].replace([np.inf,-np.inf],np.nan).dropna()
        if complete.shape[1] and len(complete)>complete.shape[1]+1:
            mardia,_=mardia_skewness(complete.to_numpy(dtype=float))
    return {"avg_abs_skew":average(skew),"avg_excess_kurtosis":average(kurt),
            "mean_abs_excess_kurtosis":average(np.abs(kurt)),
            "proportion_shapiro":average([float(p>.05) for p in shapiro_p if np.isfinite(p)]),
            "proportion_anderson":average(ad_pass) if do_anderson else np.nan,
            "mardia_stat":mardia}


def advanced_ranking(frame,do_mardia=False,do_anderson=False):
    ranked=frame.copy()
    metrics={"proportion_shapiro":False,"avg_abs_skew":True,"mean_abs_excess_kurtosis":True}
    if do_mardia: metrics["mardia_stat"]=True
    if do_anderson: metrics["proportion_anderson"]=False
    unavailable=[]; ranks=[]
    has_metric=pd.Series(False,index=ranked.index)
    for metric,ascending in metrics.items():
        values=pd.to_numeric(ranked.get(metric,pd.Series(np.nan,index=ranked.index)),errors="coerce").replace([np.inf,-np.inf],np.nan)
        if values.isna().all():
            unavailable.append(metric); continue
        has_metric |= values.notna()
        name=metric+"_rank"
        ranked[name]=values.rank(method="min",ascending=ascending).fillna(len(frame)+1)
        ranks.append(name)
    ranked["rank_sum"]=ranked[ranks].sum(axis=1) if ranks else np.nan
    ranked.loc[~has_metric,"rank_sum"]=np.nan
    ranked["overall_rank"]=ranked.rank_sum.rank(method="min")
    ranked.attrs["unavailable_metrics"]=unavailable
    return ranked
