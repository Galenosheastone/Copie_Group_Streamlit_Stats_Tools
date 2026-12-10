"""Pure arrays/bytes for UMAP exports; optional fitting dependencies load lazily."""
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import numpy as np
import pandas as pd


def axis_correlations(features,embedding):
    x,z = np.asarray(features,dtype=float),np.asarray(embedding,dtype=float)
    x,z = x-x.mean(axis=0),z-z.mean(axis=0)
    numerator = x.T@z
    denominator = np.sqrt(np.square(x).sum(axis=0)[:,None]*np.square(z).sum(axis=0)[None,:])
    return np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)


def compute_umap(features,dims,seed,n_neighbors,min_dist):
    import umap
    return umap.UMAP(n_components=dims,random_state=seed,n_jobs=1,
                     compatibility_layout=True,
                     n_neighbors=min(n_neighbors,len(features)-1),min_dist=min_dist).fit_transform(features)


def standardized_frame(features):
    from sklearn.preprocessing import StandardScaler
    return pd.DataFrame(StandardScaler().fit_transform(features),index=features.index,columns=features.columns)


def classifier_explanation(features,labels,trees,seed):
    """Both the classifier and explainer receive the identical standardized frame."""
    from xgboost import XGBClassifier
    import shap
    model = XGBClassifier(n_estimators=trees,random_state=seed,n_jobs=1)
    model.fit(features,labels)
    values = shap.TreeExplainer(model).shap_values(features)
    return values


def shap_matrix(values,n_samples,n_features):
    if isinstance(values,list):
        array = np.stack(values,axis=-1)
    else:
        array = np.asarray(values)
    multiclass = array.ndim == 3
    if multiclass:
        if array.shape[:2] != (n_samples,n_features):
            raise ValueError(f"Unexpected SHAP shape {array.shape}; expected samples × features × classes.")
        array = np.abs(array).mean(axis=2)
    if array.shape != (n_samples,n_features):
        raise ValueError(f"Unexpected SHAP shape: {array.shape}.")
    return array,multiclass


def coordinate_csv(embedding,identifiers,labels):
    frame = pd.DataFrame(embedding,columns=[f"UMAP{i+1}" for i in range(embedding.shape[1])])
    frame.insert(0,"SampleID",np.asarray(identifiers))
    frame.insert(1,"Group",np.asarray(labels))
    return frame.to_csv(index=False).encode()


def interactive_exports(figure):
    """HTML is available even if Kaleido/Chrome cannot render a static image."""
    html = figure.to_html(include_plotlyjs=True,full_html=True).encode()
    try:
        png = render_static_png(figure)
        return html,png,None
    except Exception as exc:
        return html,None,f"Static 3-D PNG is unavailable: {type(exc).__name__}: {exc}"


def render_static_png(figure, timeout=30):
    """Isolate optional browser rendering and clean up its entire process group."""
    package_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ, PYTHONPATH=package_root+os.pathsep+os.environ.get("PYTHONPATH", ""))
    process = subprocess.Popen([sys.executable,"-m","copie_stats.static_export"],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
        env=env,start_new_session=(os.name == "posix"))
    try:
        output,error = process.communicate(figure.to_json().encode(),timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid,signal.SIGKILL)
        else:
            process.kill()
        process.communicate()
        raise RuntimeError(f"Renderer exceeded {timeout} seconds; interactive HTML remains available.") from None
    if process.returncode or not output.startswith(b"\x89PNG"):
        detail=error.decode(errors="replace").strip().splitlines()
        raise RuntimeError(detail[-1][:240] if detail else "PNG renderer did not produce an image.")
    return output


def figure_png(figure):
    buf = io.BytesIO()
    figure.savefig(buf,format="png",dpi=200,bbox_inches="tight")
    return buf.getvalue()


def heldout_classifier(features,labels,trees,seed):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
    from xgboost import XGBClassifier
    train,test = train_test_split(np.arange(len(features)),stratify=labels,test_size=.2,random_state=seed)
    scaler = StandardScaler().fit(features.iloc[train])
    xtrain = pd.DataFrame(scaler.transform(features.iloc[train]),columns=features.columns)
    xtest = pd.DataFrame(scaler.transform(features.iloc[test]),columns=features.columns)
    model = XGBClassifier(n_estimators=trees,random_state=seed,n_jobs=1).fit(xtrain,labels[train])
    prediction = model.predict(xtest)
    return {"accuracy":accuracy_score(labels[test],prediction),
            "confusion":confusion_matrix(labels[test],prediction,labels=np.arange(len(np.unique(labels)))),
            "report":classification_report(labels[test],prediction,zero_division=0,output_dict=True)}


def shap_distribution_figure(values,standardized,seed,multiclass=False):
    """Render with an owned Figure; never use SHAP/pyplot's global current figure.

    Separate sessions may execute concurrently. All scatter artists, labels and
    export bytes belong to the returned Figure instance.
    """
    from matplotlib.figure import Figure
    figure=Figure(figsize=(8,6));ax=figure.subplots()
    order=np.argsort(np.abs(values).mean(axis=0))[-20:]
    rng=np.random.default_rng(seed)
    for row,index in enumerate(order):
        scatter=ax.scatter(values[:,index],row+rng.uniform(-.25,.25,len(values)),
                           c=standardized.iloc[:,index],cmap='coolwarm',vmin=-3,vmax=3,s=16,alpha=.8)
    ax.set_yticks(range(len(order)),[str(standardized.columns[i]) for i in order])
    ax.set_xlabel('Mean absolute SHAP across classes' if multiclass else 'SHAP contribution to group classifier')
    ax.axvline(0,color='gray',linewidth=.5)
    if len(order):
        figure.colorbar(scatter,ax=ax,label='Standardized feature value (color range −3 to 3)')
    figure.tight_layout()
    return figure
