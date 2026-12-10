"""Shared session-local controls and rendering for the two PLS pages."""
import hashlib
import io
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from matplotlib.patches import Ellipse
from scipy.stats import chi2
from sklearn.metrics import roc_curve, auc
from .design import DESIGNS, ASSUMPTIONS, PREPROCESSING_DISCLOSURE
from .modeling import run_analysis


def analysis_page(kind):
    prefix = "rf_pls" if kind == "rf" else "pls"
    title = "Random-Forest-guided PLS-DA" if kind == "rf" else "PLS-DA"
    st.title(title)
    st.caption(PREPROCESSING_DISCLOSURE)
    upload = st.file_uploader("Upload tidy-wide CSV",type="csv",key=f"{prefix}.upload")
    if upload is None:
        st.info("Upload a CSV to begin."); return
    content = upload.getvalue()
    try:
        data = pd.read_csv(io.BytesIO(content))
    except (ValueError,pd.errors.ParserError) as exc:
        st.error(str(exc)); return
    if data.shape[1] < 3 or data.columns.duplicated().any():
        st.error("CSV needs distinct sample-ID, class, and feature columns."); return
    st.dataframe(data.head())
    id_col = st.selectbox("Sample-ID column",list(data.columns),index=0,key=f"{prefix}.id")
    label_col = st.selectbox("Class-label column",list(data.columns),index=1,key=f"{prefix}.label")
    if id_col == label_col:
        st.error("Sample-ID and class columns must be distinct."); return
    design_label = st.selectbox("Experimental design",list(DESIGNS),key=f"{prefix}.design")
    design = DESIGNS[design_label]
    unit_col = None
    if design != "independent":
        unit_col = st.selectbox("Biological-unit column",[c for c in data if c != label_col],index=None,
                               placeholder="Select the subject/biological-unit identifier",key=f"{prefix}.unit")
    st.info(ASSUMPTIONS[design])
    candidates = [c for c in data if c not in (id_col,label_col,unit_col)]
    features = st.multiselect("Predictor features",candidates,default=candidates,key=f"{prefix}.features.{unit_col}")
    with st.form(f"{prefix}.settings"):
        test_size = st.slider("Test-set proportion",.1,.5,.2 if kind == "rf" else .3,.05)
        seed = st.number_input("Random seed",0,9999,42 if kind == "rf" else 6)
        trees = st.number_input("Random-Forest trees",50,1000,500,50) if kind == "rf" else 500
        max_components = st.number_input("Maximum components to tune",1,10,8) if kind == "pls" else 2
        n_perm = st.number_input("Permutation iterations",0,5000,1000,10,
                                help="Zero skips permutation inference; small counts have coarse p-value resolution. Every shuffle refits validation, selection, and any tuning.")
        run = st.form_submit_button("Run RF-gPLSDA" if kind == "rf" else "Run PLS-DA")
    config = dict(kind=kind,design=design,unit_col=unit_col,test_size=test_size,trees=int(trees),
                  n_perm=int(n_perm),seed=int(seed),max_components=int(max_components))
    signature = hashlib.sha256(content + json.dumps([id_col,label_col,features,config],sort_keys=True).encode()).hexdigest()
    if run:
        st.session_state.pop(f"{prefix}.result",None)
        try:
            with st.spinner("Fitting and validating the submitted workflow…"):
                result = run_analysis(data,id_col,label_col,features,**config)
            st.session_state[f"{prefix}.result"] = result
            st.session_state[f"{prefix}.signature"] = signature
        except ValueError as exc:
            st.error(str(exc)); return
    if st.session_state.get(f"{prefix}.signature") != signature or f"{prefix}.result" not in st.session_state:
        st.info("Submit these data and settings to calculate results."); return
    result = st.session_state[f"{prefix}.result"]
    render_results(result,data,id_col,label_col,prefix)


def render_results(result,data,id_col,label_col,prefix):
    classes = result["classes"]
    base = sns.color_palette("tab10",len(classes)).as_hex()
    colors = {i:st.sidebar.color_picker(str(c),base[i],key=f"{prefix}.color.{i}") for i,c in enumerate(classes)}
    vip_cut = st.sidebar.slider("VIP cutoff",0.,3.,.8,.1,key=f"{prefix}.vip")
    show_ci = st.sidebar.checkbox("Show descriptive 95% score regions",False,key=f"{prefix}.ci")
    ci_opacity = st.sidebar.slider("Score region opacity",.05,.5,.15,.05,key=f"{prefix}.ci_opacity")
    assets = {}

    def show(fig,name):
        try:
            st.pyplot(fig)
            buf = io.BytesIO(); fig.savefig(buf,format="png",dpi=200,bbox_inches="tight")
            assets[name] = buf.getvalue()
        finally:
            plt.close(fig)

    st.subheader("Model performance")
    st.dataframe(pd.DataFrame({"Metric":["Fitted training R²","Held-out R² (true encoded responses)",
                          "Training out-of-fold Q²","Training accuracy","Held-out accuracy","Permutation p-value (Q²)"],
                    "Value":[result["r2_train"],result["r2_test"],result["q2"],result["train_accuracy"],result["accuracy"],result["permutation_p"]]}),hide_index=True)
    st.caption(f"Binary response: 0/1; multiclass: one-hot. Class order: {classes}. "
               f"Q² uses {len(result['cv']['folds'])} training folds and 1 − pooled prediction SSE / pooled null SSE. "
               "The null prediction is each fold's training-response mean across biological units; sums pool units and response columns. "
               "Repeated predictions are averaged per unit before all validation metrics. Score plots retain individual measurements. "
               "R² uses the corresponding evaluated set's mean and variance-weighted response aggregation. The holdout is excluded from tuning and permutation inference.")
    st.code(result["report"])
    if not result["component_table"].empty:
        st.subheader("Component tuning on the training set")
        st.dataframe(result["component_table"],hide_index=True)
        st.caption("These inner-CV values choose the final fit. Predictive Q² above uses a separate outer training CV loop with tuning repeated inside each fold.")
    if result["model"].rf is not None:
        importance = pd.Series(result["model"].rf.feature_importances_,index=result["model"].feature_names).sort_values().tail(30)
        fig,ax = plt.subplots(figsize=(7,8)); importance.plot.barh(ax=ax)
        ax.set_title("Observed training RF feature importance"); show(fig,"rf_importance.png")
    for subset in ("train","test"):
        scores = result[f"scores_{subset}"]
        labels = result[f"y_{subset}"]
        fig,ax = plt.subplots(figsize=(7,5))
        for i,name in enumerate(classes):
            mask = labels == i
            second = scores[mask,1] if scores.shape[1] > 1 else np.zeros(mask.sum())
            ax.scatter(scores[mask,0],second,label=name,color=colors[i],alpha=.8)
            if show_ci and scores.shape[1] > 1 and mask.sum() >= 3:
                points = scores[mask,:2]
                covariance = np.cov(points,rowvar=False)
                eigenvalues,eigenvectors = np.linalg.eigh(covariance)
                if np.isfinite(eigenvalues).all() and (eigenvalues>0).all():
                    order = np.argsort(eigenvalues)[::-1]
                    eigenvalues,eigenvectors = eigenvalues[order],eigenvectors[:,order]
                    widths = 2*np.sqrt(eigenvalues*chi2.ppf(.95,2))
                    angle = np.degrees(np.arctan2(eigenvectors[1,0],eigenvectors[0,0]))
                    ax.add_patch(Ellipse(points.mean(axis=0),widths[0],widths[1],angle=angle,
                                         facecolor=colors[i],edgecolor=colors[i],alpha=ci_opacity))
        ax.set_xlabel("PLS 1")
        ax.set_ylabel("PLS 2" if scores.shape[1] > 1 else "One-component model (no second score)")
        ax.set_title("Observed model — " + ("training scores" if subset == "train" else "held-out scores"))
        if scores.shape[1] == 1:
            ax.set_yticks([])
        ax.legend(); show(fig,f"scores_{subset}.png")
        if scores.shape[1] >= 3:
            import plotly.express as px
            frame = pd.DataFrame(scores[:,:3],columns=["PLS1","PLS2","PLS3"])
            frame["Class"] = [classes[i] for i in labels]
            plot = px.scatter_3d(frame,x="PLS1",y="PLS2",z="PLS3",color="Class",
                                 color_discrete_map={name:colors[i] for i,name in enumerate(classes)})
            st.plotly_chart(plot)
            assets[f"scores_{subset}_interactive.html"] = plot.to_html(include_plotlyjs=True).encode()
    vip = result["vip"]
    st.subheader("Variable importance in the observed PLS fit")
    st.dataframe(vip,hide_index=True)
    selected = vip.loc[vip.VIP >= vip_cut].head(30).sort_values("VIP")
    if not selected.empty:
        fig,(ax,hm) = plt.subplots(1,2,figsize=(12,7),gridspec_kw={"width_ratios":[3,2]})
        ax.hlines(selected.Feature,0,selected.VIP); ax.scatter(selected.VIP,selected.Feature)
        ax.set_xlabel("VIP"); ax.set_title(f"VIP ≥ {vip_cut} (up to 30)")
        means = data.groupby(label_col,sort=False)[list(selected.Feature)].mean().T
        sns.heatmap(means,cmap="viridis",ax=hm)
        hm.set_title("Descriptive uploaded group means")
        fig.tight_layout(); show(fig,"vip_heatmap.png")
    else:
        st.info("No selected feature meets this display-only VIP cutoff.")
    fig,ax = plt.subplots(figsize=(5,4))
    sns.heatmap(result["confusion"],annot=True,fmt="d",xticklabels=classes,yticklabels=classes,ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); show(fig,"confusion.png")
    fig,ax = plt.subplots(figsize=(6,5))
    y,pred = result["evaluation_test"]["labels"],result["evaluation_test"]["prediction"]
    for i in ([1] if len(classes)==2 else range(len(classes))):
        binary = (y == i).astype(int)
        if len(np.unique(binary)) < 2:
            continue
        score = pred[:,0] if len(classes)==2 else pred[:,i]
        fpr,tpr,_ = roc_curve(binary,score)
        ax.plot(fpr,tpr,label=f"{classes[i]}: AUC {auc(fpr,tpr):.3f}")
    ax.plot([0,1],[0,1],"--",color="gray"); ax.legend(); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Held-out ROC (PLS response scores)"); show(fig,"roc.png")
    if len(result["permutation_scores"]):
        fig,ax = plt.subplots(figsize=(7,4))
        ax.hist(result["permutation_scores"],bins=min(30,max(1,len(result["permutation_scores"]))))
        ax.axvline(result["q2"],color="red",label=f"Observed Q²; p={result['permutation_p']:.4g}")
        ax.set_xlabel("Training out-of-fold Q²"); ax.legend(); show(fig,"permutation_q2.png")
    else:
        st.info("Permutation inference was skipped (zero iterations).")
    assets["vip.csv"] = vip.to_csv(index=False).encode()
    assets["parameters.json"] = json.dumps(result["parameters"],indent=2).encode()
    assets["metrics.txt"] = (f"Training R2: {result['r2_train']}\nHeld-out R2: {result['r2_test']}\n"
                             f"Training Q2: {result['q2']}\nPermutation p: {result['permutation_p']}\n\n" + result["report"] +
                             "\n" + ASSUMPTIONS[result["parameters"]["design"]] + "\n" + PREPROCESSING_DISCLOSURE).encode()
    assets["confusion.csv"] = pd.DataFrame(result["confusion"],index=classes,columns=classes).to_csv().encode()
    for subset in ("train","test"):
        frame = pd.DataFrame(result[f"prediction_{subset}"],columns=["response_1"] if len(classes)==2 else [str(c) for c in classes])
        frame.insert(0,"SampleID",data.iloc[result[f"{subset}_indices"]][id_col].to_numpy())
        frame.insert(1,"Actual class",[classes[i] for i in result[f"y_{subset}"]])
        assets[f"predictions_{subset}.csv"] = frame.to_csv(index=False).encode()
        scores = pd.DataFrame(result[f"scores_{subset}"],columns=[f"PLS{i+1}" for i in range(result[f"scores_{subset}"].shape[1])])
        scores.insert(0,"SampleID",frame.SampleID)
        assets[f"scores_{subset}.csv"] = scores.to_csv(index=False).encode()
        evaluated = result[f"evaluation_{subset}"]
        unit_frame = pd.DataFrame(evaluated["prediction"], columns=["response_1"] if len(classes)==2 else [str(c) for c in classes])
        unit_frame.insert(0,"Biological unit",evaluated["units"])
        unit_frame.insert(1,"Actual class",[classes[i] for i in evaluated["labels"]])
        assets[f"evaluated_predictions_{subset}.csv"] = unit_frame.to_csv(index=False).encode()
    cv = result["cv"]["evaluation"]
    cv_frame = pd.DataFrame({"Biological unit":cv["units"]})
    for i in range(cv["target"].shape[1]):
        for field in ("target","prediction","baseline"):
            cv_frame[f"{field}_{i+1}"] = cv[field][:,i]
    assets["out_of_fold_predictions.csv"] = cv_frame.to_csv(index=False).encode()
    assets["permutation_q2.csv"] = pd.Series(result["permutation_scores"],name="Q2").to_csv(index=False).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,content in assets.items(): archive.writestr(name,content)
    st.download_button("Download results ZIP",buf.getvalue(),f"{prefix}_results.zip","application/zip")
