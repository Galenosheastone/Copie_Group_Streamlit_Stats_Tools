"""Training-only selection/tuning and design-aware out-of-sample PLS validation."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, r2_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from .design import validate_design, permute_labels, q2_from_predictions, permutation_pvalue, aggregate_units


def encode_response(y, n_classes):
    y = np.asarray(y, dtype=int)
    return y.reshape(-1,1).astype(float) if n_classes == 2 else np.eye(n_classes)[y]


def decode_response(prediction):
    pred = np.asarray(prediction)
    return (pred.ravel() > .5).astype(int) if pred.shape[1] == 1 else pred.argmax(axis=1)


def _unit_rows(y, units, design):
    unique = pd.unique(units)
    strata = np.array([y[units == u][0] for u in unique])
    return unique, strata


def holdout_indices(y, units, design, test_size, seed):
    unique, strata = _unit_rows(y,units,design)
    try:
        train_units, test_units = train_test_split(unique, test_size=test_size, stratify=strata,
                                                   random_state=seed)
    except ValueError as exc:
        raise ValueError(f"Cannot create the requested biological-unit holdout: {exc}") from exc
    train = np.concatenate([np.flatnonzero(units == u) for u in train_units])
    test = np.concatenate([np.flatnonzero(units == u) for u in test_units])
    if set(y[train]) != set(y) or set(y[test]) != set(y):
        raise ValueError("Every class must occur in both training and held-out observations.")
    return train, test


def cv_indices(y, units, design, seed, max_folds=5):
    unique, strata = _unit_rows(y,units,design)
    folds = min(max_folds, pd.Series(strata).value_counts().min())
    folds = int(folds)
    if folds < 2:
        raise ValueError("Validation needs at least two training biological units per class in every resampling level.")
    splitter = StratifiedKFold(folds,shuffle=True,random_state=seed)
    return [(np.flatnonzero(np.isin(units,unique[a])), np.flatnonzero(np.isin(units,unique[b])))
            for a,b in splitter.split(unique,strata)]


@dataclass
class ObservedModel:
    feature_names: list
    selected_names: list
    scaler: object
    pls: object
    rf: object = None
    selector: object = None

    def selected(self, frame):
        # Explicit name-based reordering is also used for subsequent predictions.
        values = frame.loc[:,self.feature_names]
        return self.selector.transform(values) if self.selector is not None else values.to_numpy(dtype=float)

    def predict(self, frame):
        return np.asarray(self.pls.predict(self.scaler.transform(self.selected(frame)))).reshape(len(frame),-1)

    def scores(self, frame):
        return self.pls.transform(self.scaler.transform(self.selected(frame)))


def fit_model(X,y,n_classes,kind,seed,trees=500,components=2):
    rf = selector = None
    selected = X.to_numpy(dtype=float)
    names = list(X.columns)
    if kind == "rf":
        rf = RandomForestClassifier(n_estimators=trees,random_state=seed,n_jobs=1).fit(X,y)
        if not np.any(rf.feature_importances_ > 0):
            raise ValueError("RF found no informative features in a training fold.")
        selector = SelectFromModel(rf,prefit=True,threshold="mean").fit(X,y)
        selected = selector.transform(X)
        names = list(X.columns[selector.get_support()])
    scaler = StandardScaler().fit(selected)
    scaled = scaler.transform(selected)
    feasible = min(len(X)-1,selected.shape[1],np.linalg.matrix_rank(scaled))
    if feasible < 1:
        raise ValueError("No varying predictor remains in a training fold.")
    count = min(int(components),int(feasible))
    # Standardize X exactly once. Nominal response columns are not ordinal targets.
    pls = PLSRegression(n_components=count,scale=False).fit(scaled,encode_response(y,n_classes))
    return ObservedModel(list(X.columns),names,scaler,pls,rf,selector)


def tune_components(X,y,units,design,n_classes,seed,max_components):
    folds = cv_indices(y,units,design,seed)
    ranks = [np.linalg.matrix_rank(StandardScaler().fit_transform(X.iloc[a])) for a,_ in folds]
    upper = int(min(max_components,min(ranks),min(len(a)-1 for a,_ in folds),X.shape[1]))
    if upper < 1:
        raise ValueError("Component tuning has no feasible nonconstant predictor.")
    target = encode_response(y,n_classes)
    candidates = []
    for n in range(1,upper+1):
        pred, null = np.empty_like(target),np.empty_like(target)
        for train,valid in folds:
            model = fit_model(X.iloc[train],y[train],n_classes,"pls",seed,components=n)
            pred[valid] = model.predict(X.iloc[valid])
            null[valid] = aggregate_units(encode_response(y[train],n_classes), units[train]).mean(axis=0)
        candidates.append({"Components":n,"Inner-CV Q²":q2_from_predictions(
            aggregate_units(target,units), aggregate_units(pred,units), aggregate_units(null,units))})
    table = pd.DataFrame(candidates)
    if not np.isfinite(table["Inner-CV Q²"]).all():
        raise ValueError("Component tuning produced a nonfinite validation statistic.")
    best = table["Inner-CV Q²"].max()
    selected = int(table.loc[table["Inner-CV Q²"] >= best-1e-12,"Components"].iloc[0])
    return selected,table


def cross_validate(X,y,units,design,n_classes,kind,seed,trees=500,max_components=8):
    target = encode_response(y,n_classes)
    pred, null = np.empty_like(target),np.empty_like(target)
    folds = cv_indices(y,units,design,seed)
    details = []
    for index,(train,valid) in enumerate(folds):
        count = 2
        if kind == "pls":
            count,_ = tune_components(X.iloc[train],y[train],units[train],design,n_classes,
                                      seed+index+101,max_components)
        model = fit_model(X.iloc[train],y[train],n_classes,kind,seed+index+101,trees,count)
        pred[valid] = model.predict(X.iloc[valid])
        null[valid] = aggregate_units(encode_response(y[train],n_classes), units[train]).mean(axis=0)
        details.append({"train":train,"validation":valid,"features":model.selected_names,
                        "components":model.pls.n_components})
    evaluation = {"units":pd.unique(units), "target":aggregate_units(target,units),
                  "prediction":aggregate_units(pred,units), "baseline":aggregate_units(null,units)}
    return {"q2":q2_from_predictions(evaluation["target"],evaluation["prediction"],evaluation["baseline"]),
            "prediction":pred,"baseline":null,"folds":details,"evaluation":evaluation}


def vip_table(model):
    t,w,q = model.pls.x_scores_,model.pls.x_weights_,model.pls.y_loadings_
    contribution = np.diag(t.T@t@q.T@q)
    norms = np.linalg.norm(w,axis=0)
    weights = np.divide(w,norms,out=np.zeros_like(w),where=norms>0)
    vip = np.sqrt(len(w)*(weights**2@contribution)/contribution.sum()) if contribution.sum()>0 else np.full(len(w),np.nan)
    return pd.DataFrame({"Feature":model.selected_names,"VIP":vip}).sort_values("VIP",ascending=False)


def run_analysis(data,id_col,label_col,feature_cols,*,kind="rf",design="independent",unit_col=None,
                 test_size=.2,trees=500,n_perm=1000,seed=42,max_components=8):
    if kind not in ("rf","pls"):
        raise ValueError("Unknown model kind.")
    if id_col == label_col or data.columns.duplicated().any():
        raise ValueError("Sample-ID, class, and feature columns must be distinct.")
    if int(n_perm) != n_perm or n_perm < 0:
        raise ValueError("Permutation count must be a nonnegative integer.")
    if not feature_cols or len(set(feature_cols)) != len(feature_cols):
        raise ValueError("Select at least one distinct numeric feature.")
    if {id_col,label_col,unit_col}.intersection(feature_cols):
        raise ValueError("Identifiers, response, and biological units cannot be predictor features.")
    if data[id_col].isna().any() or data[label_col].isna().any():
        raise ValueError("Sample IDs and class labels must not be missing.")
    if design == "independent" and data[id_col].duplicated().any():
        raise ValueError("Repeated sample IDs require an explicit biological-unit design or corrected identifiers.")
    X = data.loc[:,feature_cols].apply(pd.to_numeric,errors="coerce").astype(float)
    if not np.isfinite(X.to_numpy()).all():
        bad = list(X.columns[~np.isfinite(X.to_numpy()).all(axis=0)])
        raise ValueError("Model inputs must be finite numeric values. Affected features: " + ", ".join(map(str,bad)))
    if design != "independent" and (unit_col is None or unit_col == label_col):
        raise ValueError("Select an explicit biological-unit column distinct from the class label.")
    y,classes = pd.factorize(data[label_col].astype(str),sort=False)
    k = len(classes)
    units = validate_design(y,None if unit_col is None else data[unit_col].to_numpy(),design)
    train,test = holdout_indices(y,units,design,test_size,seed)
    Xtr,Xte,ytr,yte = X.iloc[train],X.iloc[test],y[train],y[test]
    utr = units[train]
    cv = cross_validate(Xtr,ytr,utr,design,k,kind,seed,trees,max_components)
    component_table = pd.DataFrame()
    components = 2
    if kind == "pls":
        components,component_table = tune_components(Xtr,ytr,utr,design,k,seed,max_components)
    observed = fit_model(Xtr,ytr,k,kind,seed,trees,components)
    train_pred,test_pred = observed.predict(Xtr),observed.predict(Xte)
    scores = observed.scores(Xte)
    evaluation = {}
    for subset, ys, ps, us in (("train",ytr,train_pred,utr),("test",yte,test_pred,units[test])):
        evaluation[subset] = {"units":pd.unique(us), "target":aggregate_units(encode_response(ys,k),us),
                              "prediction":aggregate_units(ps,us),
                              "labels":np.asarray([ys[us == u][0] for u in pd.unique(us)])}
    etr, ete = evaluation["train"], evaluation["test"]
    labels = decode_response(ete["prediction"])
    permutation_scores = []
    rng = np.random.default_rng(seed)
    for _ in range(int(n_perm)):
        shuffled = permute_labels(ytr,utr,design,rng)
        shuffled_cv = cross_validate(Xtr,shuffled,utr,design,k,kind,seed,trees,max_components)
        permutation_scores.append(shuffled_cv["q2"])
    return {
        "model":observed,"classes":list(classes),"train_indices":train,"test_indices":test,
        "train_units":utr,"test_units":units[test],"y_train":ytr,"y_test":yte,
        "target_train":encode_response(ytr,k),"target_test":encode_response(yte,k),
        "prediction_train":train_pred,"prediction_test":test_pred,"scores_test":scores,
        "evaluation_train":etr,"evaluation_test":ete,
        "scores_train":observed.scores(Xtr),"cv":cv,"q2":cv["q2"],
        "r2_train":r2_score(etr["target"],etr["prediction"],multioutput="variance_weighted",force_finite=False),
        "r2_test":r2_score(ete["target"],ete["prediction"],multioutput="variance_weighted",force_finite=False),
        "accuracy":accuracy_score(ete["labels"],labels),"train_accuracy":accuracy_score(etr["labels"],decode_response(etr["prediction"])),
        "confusion":confusion_matrix(ete["labels"],labels,labels=np.arange(k)),
        "report":classification_report(ete["labels"],labels,labels=np.arange(k),target_names=list(classes),zero_division=0),
        "vip":vip_table(observed),"component_table":component_table,
        "permutation_scores":np.asarray(permutation_scores),"permutation_p":permutation_pvalue(cv["q2"],permutation_scores),
        "parameters":{"kind":kind,"design":design,"unit_column":unit_col,"id_column":id_col,"label_column":label_col,
                      "features":list(feature_cols),"test_size":test_size,"trees":trees,"permutations":n_perm,
                      "seed":seed,"max_components":max_components,"actual_components":observed.pls.n_components,
                      "response_encoding":"binary 0/1; nominal multiclass one-hot, classes in first-observed order",
                      "q2_baseline":"fold-training mean response over biological units; pooled SSE over units and response columns",
                      "metric_unit":"biological unit; repeated continuous predictions averaged before scoring",
                      "folds":len(cv["folds"])}
    }
