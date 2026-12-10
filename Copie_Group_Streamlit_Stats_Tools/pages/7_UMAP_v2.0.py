#!/usr/bin/env python3
"""Session-local UMAP analysis with bounded caches and in-memory downloads."""
import hashlib
import io
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns
import plotly.express as px
import streamlit as st
from sklearn.metrics import silhouette_score,silhouette_samples
from sklearn.manifold import trustworthiness
from copie_stats.umap_analysis import (compute_umap,standardized_frame,classifier_explanation,
    shap_matrix,axis_correlations,coordinate_csv,interactive_exports,figure_png,heldout_classifier,shap_distribution_figure)

st.set_page_config(page_title="UMAP Metabolomics",layout="wide")
st.title("🔬 UMAP-based Multivariate Analysis")
st.caption("Upload a processed matrix: sample ID, group, then numeric features. Embeddings describe the uploaded observations. Classifier validation assumes independent observations and cannot validate preprocessing performed before upload.")

@st.cache_data(ttl=3600,max_entries=10,show_spinner="Scaling and embedding…")
def cached_embedding(features,dims,seed,n_neighbors,min_dist,content_digest):
    return compute_umap(features,dims,seed,n_neighbors,min_dist)

@st.cache_data(ttl=3600,max_entries=10,show_spinner="Explaining group classifier…")
def cached_shap(features,labels,trees,seed,content_digest):
    return classifier_explanation(features,labels,trees,seed)

@st.cache_data(ttl=3600,max_entries=10,show_spinner="Validating group classifier…")
def cached_classifier(features,labels,trees,seed,content_digest):
    return heldout_classifier(features,labels,trees,seed)

upload = st.file_uploader("Choose CSV file",type="csv",key="umap.upload")
if upload is None:
    st.info("Upload a CSV to begin."); st.stop()
content = upload.getvalue()
content_digest = hashlib.sha256(content).hexdigest()
try:
    data = pd.read_csv(io.BytesIO(content))
    if data.shape[1] < 3 or data.columns.duplicated().any() or len(data)<5:
        raise ValueError("CSV needs at least five samples and distinct sample-ID, group, and feature columns.")
    if data.iloc[:,:2].isna().any().any():
        raise ValueError("Sample identifiers and groups must not be missing.")
    features = data.iloc[:,2:].apply(pd.to_numeric,errors="coerce")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Features must contain finite numeric values. Review missing or nonnumeric entries before embedding.")
    labels,groups = pd.factorize(data.iloc[:,1].astype(str),sort=False)
    if not 1<len(groups)<len(data):
        raise ValueError("At least two groups, with fewer groups than observations, are required.")
except (ValueError,pd.errors.ParserError) as exc:
    st.error(str(exc)); st.stop()
with st.form("umap.settings"):
    seed = st.number_input("Random seed",0,9999,42)
    neighbors = st.slider("UMAP n_neighbors",5,100,15)
    distance = st.slider("UMAP min_dist",0.,1.,.1,.01)
    trees = st.slider("XGBoost trees",100,1000,500,50)
    explain = st.checkbox("Compute SHAP analysis",True)
    run = st.form_submit_button("Run analysis")
parameters = dict(seed=int(seed),n_neighbors=int(neighbors),min_dist=distance,trees=int(trees),shap=explain)
signature = hashlib.sha256(content+json.dumps(parameters,sort_keys=True).encode()).hexdigest()
if run:
    try:
        scaled = standardized_frame(features)
        embedding2 = cached_embedding(scaled,2,int(seed),int(neighbors),distance,content_digest)
        embedding3 = cached_embedding(scaled,3,int(seed),int(neighbors),distance,content_digest)
    except (ValueError, TypeError) as exc:
        st.error(f"Embedding unavailable: {exc}"); st.stop()
    result = {"scaled":scaled,"embedding2":embedding2,"embedding3":embedding3,"parameters":parameters}
    try:
        result["classifier"] = cached_classifier(features,labels,int(trees),int(seed),content_digest)
    except ValueError as exc:
        result["classifier_error"] = str(exc)
    if explain:
        try:
            result["shap"] = cached_shap(scaled,labels,int(trees),int(seed),content_digest)
        except (ValueError,ImportError,RuntimeError) as exc:
            result["shap_error"] = str(exc)
    st.session_state["umap.result"] = result
    st.session_state["umap.signature"] = signature
if st.session_state.get("umap.signature") != signature:
    st.info("Submit the current upload and parameters to show results."); st.stop()
result = st.session_state["umap.result"]
e2,e3 = result["embedding2"],result["embedding3"]
assets = {"umap_2d.csv":coordinate_csv(e2,data.iloc[:,0],data.iloc[:,1]),
          "umap_3d.csv":coordinate_csv(e3,data.iloc[:,0],data.iloc[:,1]),
          "parameters.json":json.dumps(parameters,indent=2).encode()}

def show_figure(fig,name):
    try:
        st.pyplot(fig)
        assets[name] = figure_png(fig)
    finally:
        plt.close(fig)

fig = Figure(figsize=(7,5)); ax = fig.subplots()
for i,name in enumerate(groups):
    mask = labels==i
    ax.scatter(e2[mask,0],e2[mask,1],label=name,alpha=.8)
ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2"); ax.legend(); ax.set_title("UMAP (2-D)")
show_figure(fig,"umap_2d.png")
frame3 = pd.DataFrame(e3,columns=["UMAP1","UMAP2","UMAP3"])
frame3["Group"] = data.iloc[:,1].astype(str).to_numpy()
frame3["SampleID"] = data.iloc[:,0].to_numpy()
plot = px.scatter_3d(frame3,x="UMAP1",y="UMAP2",z="UMAP3",color="Group",hover_name="SampleID")
st.plotly_chart(plot)
if st.session_state.get("umap.export_signature") != signature:
    st.session_state["umap.interactive_export"] = interactive_exports(plot)
    st.session_state["umap.export_signature"] = signature
html,png,error = st.session_state["umap.interactive_export"]
assets["umap_3d_interactive.html"] = html
if png is not None: assets["umap_3d.png"] = png
if error: st.info(error)
correlation = axis_correlations(result["scaled"],e2)
corr_table = pd.DataFrame(correlation,index=features.columns,columns=["Correlation with UMAP1","Correlation with UMAP2"])
corr_table["Sum of absolute correlations"] = np.abs(correlation).sum(axis=1)
st.subheader("Features correlated with the embedding axes")
st.dataframe(corr_table.sort_values("Sum of absolute correlations",ascending=False).head(15))
assets["axis_correlations.csv"] = corr_table.to_csv().encode()
if "shap" in result:
    values,multiclass = shap_matrix(result["shap"],len(features),features.shape[1])
    st.subheader("SHAP: explanation of the XGBoost group classifier")
    st.caption("SHAP describes the group classifier fitted on all uploaded observations using standardized metabolites. Held-out accuracy comes from a separate training-only fit. " +
               ("Multiclass displays average absolute contributions across classes; signed effects are not represented." if multiclass else "Signed contributions describe the binary group classifier."))
    importance = pd.DataFrame({"Feature":features.columns,"Mean absolute SHAP":np.abs(values).mean(axis=0)}).sort_values("Mean absolute SHAP",ascending=False)
    st.dataframe(importance)
    assets["classifier_shap.csv"] = importance.to_csv(index=False).encode()
    fig = Figure(figsize=(7,6)); ax = fig.subplots()
    importance.head(20).iloc[::-1].plot.barh(x="Feature",y="Mean absolute SHAP",legend=False,ax=ax)
    show_figure(fig,"classifier_shap.png")
    with st.expander("Classifier SHAP distribution"):
        fig = shap_distribution_figure(values,result["scaled"],int(seed),multiclass)
        show_figure(fig,"classifier_shap_distribution.png")
if "shap_error" in result: st.warning("Classifier SHAP unavailable: " + result["shap_error"])
k = min(5,(len(data)-1)//2)
metrics = {"Trustworthiness (2-D)":trustworthiness(result["scaled"],e2,n_neighbors=k),
           "Trustworthiness (3-D)":trustworthiness(result["scaled"],e3,n_neighbors=k),
           "Silhouette (2-D)":silhouette_score(e2,labels)}
if "classifier" in result:
    metrics["Held-out XGBoost accuracy"] = result["classifier"]["accuracy"]
    fig = Figure(figsize=(5,4)); ax = fig.subplots()
    sns.heatmap(result["classifier"]["confusion"],annot=True,fmt="d",xticklabels=groups,yticklabels=groups,ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); show_figure(fig,"classifier_confusion.png")
    assets["classifier_report.json"] = json.dumps(result["classifier"]["report"],indent=2).encode()
else:
    st.warning("Held-out classifier unavailable: " + result.get("classifier_error","unknown reason"))
st.subheader("Validation and descriptive metrics")
st.dataframe(pd.DataFrame({"Metric":list(metrics),"Value":list(metrics.values())}),hide_index=True)
assets["metrics.json"] = json.dumps(metrics,indent=2).encode()
fig = Figure(figsize=(7,4)); ax = fig.subplots()
values = silhouette_samples(e2,labels)
for i,name in enumerate(groups): ax.plot(np.sort(values[labels==i]),label=name)
ax.set_ylabel("Silhouette coefficient"); ax.set_xlabel("Ordered observations within group"); ax.legend()
show_figure(fig,"silhouette.png")
st.subheader("Downloads")
for name,payload in assets.items():
    if name.endswith((".html",".png",".csv")):
        mime = "text/html" if name.endswith(".html") else "image/png" if name.endswith(".png") else "text/csv"
        st.download_button("Download " + name,payload,name,mime,key=f"umap.download.{name}",on_click="ignore")
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as archive:
    for name,payload in assets.items(): archive.writestr(name,payload)
st.download_button("Download UMAP results ZIP",buf.getvalue(),"umap_results.zip","application/zip",on_click="ignore")
