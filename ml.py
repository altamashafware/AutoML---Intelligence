import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn import linear_model as lm, tree, ensemble as en, svm, neighbors as nb
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn import metrics as m
import extra

SEED, MAX_ROWS = 42, 50000

def read(src, name):
    if name.lower().endswith(".csv"): df = pd.read_csv(src)
    elif name.lower().endswith(".xlsx"): df = pd.read_excel(src)
    else: raise ValueError("Upload a .csv or .xlsx file.")
    if len(df) < 20 or df.shape[1] < 2: raise ValueError("Need at least 20 rows and 2 columns.")
    df.columns = df.columns.astype(str)
    return df

def profile(df):
    cols = [{"name": c, "type": str(df[c].dtype), "missing": int(df[c].isna().sum()),
             "unique": int(df[c].nunique())} for c in df]
    return {"rows": len(df), "duplicates": int(df.duplicated().sum()), "columns": cols}

def detect(y):
    n = y.nunique()
    if n < 2: raise ValueError("The target needs at least two different values.")
    if pd.api.types.is_numeric_dtype(y) and n > 15: return "regression"
    if n > 50: raise ValueError("The target has too many text categories to predict.")
    return "classification"

def models(task):
    if task == "regression":
        return {"Linear": lm.LinearRegression(), "Ridge": lm.Ridge(), "Lasso": lm.Lasso(max_iter=5000),
          "Decision tree": tree.DecisionTreeRegressor(max_depth=8, random_state=SEED),
          "Random forest": en.RandomForestRegressor(100, random_state=SEED),
          "Gradient boosting": en.GradientBoostingRegressor(random_state=SEED),
          "SVR": svm.SVR(), "KNN": nb.KNeighborsRegressor()}
    bal = {"class_weight": "balanced"}
    return {"Logistic regression": lm.LogisticRegression(max_iter=2000, **bal),
      "Decision tree": tree.DecisionTreeClassifier(max_depth=8, random_state=SEED, **bal),
      "Random forest": en.RandomForestClassifier(100, random_state=SEED, class_weight="balanced_subsample"),
      "Gradient boosting": en.GradientBoostingClassifier(random_state=SEED),
      "SVM": svm.SVC(**bal), "KNN": nb.KNeighborsClassifier(), "Naive Bayes": GaussianNB()}

def train(df, target, task="auto", tune="none", n_iter=8, folds=5):
    if target not in df: raise ValueError("Choose a target column.")
    notes, risks = [], []
    data = df.drop_duplicates().dropna(subset=[target])
    notes.append(f"Removed {len(df)-len(data)} duplicate or missing-target rows (your file is unchanged).")
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=SEED); notes.append(f"Sampled {MAX_ROWS} rows.")
    y, X = data[target], data.drop(columns=target)
    detected = detect(y)
    task = detected if task == "auto" else task
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression needs a numeric target.")
    for c in list(X):
        unique_id = X[c].nunique() == len(X) and not pd.api.types.is_float_dtype(X[c])
        if X[c].nunique() <= 1 or unique_id or pd.api.types.is_datetime64_any_dtype(X[c]):
            X = X.drop(columns=c); notes.append(f"Excluded {c} (constant, ID-like or date).")
    if X.empty: raise ValueError("No usable feature columns remain.")
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X if c not in num]
    X[cat] = X[cat].astype(object).where(X[cat].notna(), np.nan).map(lambda v: v if pd.isna(v) else str(v))
    clf = task == "classification"
    if clf:
        y = y.astype(str).astype(object); counts = y.value_counts()
        if counts.min() < 5: raise ValueError("Each class needs at least 5 rows.")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y if clf else None)
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
            ("code", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False))]), cat)])
    cv = (StratifiedKFold if clf else KFold)(min(max(folds, 3), 10), shuffle=True, random_state=SEED)
    score = "f1_macro" if clf else "neg_root_mean_squared_error"
    results, fitted = [], {}
    for name, est in models(task).items():
        if name in ("SVM", "SVR") and len(Xtr) > 5000:
            notes.append(f"Skipped {name}: too slow above 5,000 rows."); continue
        try:
            p = Pipeline([("prep", prep), ("model", est)])
            s = cross_val_score(p, Xtr, ytr, cv=cv, scoring=score, error_score="raise")
            p.fit(Xtr, ytr); pred = p.predict(Xte)
            if clf:
                pr, rc, f1, _ = m.precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
                r = {"Accuracy": m.accuracy_score(yte, pred), "Precision": pr, "Recall": rc, "F1": f1}
                if y.nunique() == 2:
                    z = p.predict_proba(Xte)[:, 1] if hasattr(p, "predict_proba") else p.decision_function(Xte)
                    r["ROC AUC"] = m.roc_auc_score(yte, z)
                train_s = m.f1_score(ytr, p.predict(Xtr), average="macro")
            else:
                mse = m.mean_squared_error(yte, pred)
                r = {"MAE": m.mean_absolute_error(yte, pred), "MSE": mse, "RMSE": mse**.5, "R2": m.r2_score(yte, pred)}
                train_s = m.r2_score(ytr, p.predict(Xtr))
            results.append({"model": name, "cv": float(s.mean()), "cv_std": float(s.std()),
                            "train": float(train_s), "test": {k: float(v) for k, v in r.items()}})
            fitted[name] = p
        except Exception as e:
            notes.append(f"{name} failed: {e}")
    if not results: raise ValueError("Every algorithm failed. " + notes[-1])
    results.sort(key=lambda r: -r["cv"])   # chosen on training folds, never on the test set
    best = results[0]; model = fitted[best["model"]]
    tuning = None
    if tune != "none" and best["model"] in extra.GRIDS:
        found = extra.tune(model, best["model"], tune, min(max(n_iter, 1), 20), cv, score, Xtr, ytr)
        key = "F1" if clf else "RMSE"
        def test_of(p):
            pred = p.predict(Xte)
            return float(m.f1_score(yte, pred, average="macro") if clf else m.mean_squared_error(yte, pred)**.5)
        better = bool(found.best_score_ > best["cv"])
        tuning = {"metric": key, "baseline_cv": abs(best["cv"]), "tuned_cv": abs(float(found.best_score_)),
                  "baseline_test": test_of(model), "tuned_test": test_of(found.best_estimator_), "used": better,
                  "params": {k[7:]: v for k, v in found.best_params_.items()}}
        if better:
            model = found.best_estimator_
            best["cv"], best["cv_std"] = float(found.best_score_), float(found.cv_results_["std_test_score"][found.best_index_])
            pred = model.predict(Xte)
            if clf:
                pr, rc, f1, _ = m.precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
                best["test"].update({"Accuracy": float(m.accuracy_score(yte, pred)), "Precision": float(pr), "Recall": float(rc), "F1": float(f1)})
                if "ROC AUC" in best["test"]:
                    z = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(Xte)
                    best["test"]["ROC AUC"] = float(m.roc_auc_score(yte, z))
                best["train"] = float(m.f1_score(ytr, model.predict(Xtr), average="macro"))
            else:
                mse = float(m.mean_squared_error(yte, pred))
                best["test"] = {"MAE": float(m.mean_absolute_error(yte, pred)), "MSE": mse, "RMSE": mse**.5, "R2": float(m.r2_score(yte, pred))}
                best["train"] = float(m.r2_score(ytr, model.predict(Xtr)))
    base = (DummyClassifier(strategy="most_frequent") if clf else DummyRegressor())
    base_cv = cross_val_score(base, Xtr, ytr, cv=cv, scoring=score).mean()
    test_s = best["test"]["F1" if clf else "R2"]
    if len(data) < 200: risks.append(("High", "Little data: scores may swing widely. Collect more rows."))
    if clf and counts.min()/counts.max() < .25: risks.append(("Medium", "Class imbalance: check recall, not only accuracy."))
    if best["train"]-test_s > .1: risks.append(("High", "Possible overfitting: training score is well above test score."))
    if best["cv"] <= base_cv + abs(base_cv)*.05: risks.append(("High", "Barely beats a naive guess. Add better features."))
    if test_s > .995: risks.append(("High", "Near-perfect score: check for a column that leaks the answer."))
    if clf and best["test"].get("ROC AUC", 1) < .6: risks.append(("High", "Weak on test data, close to guessing or worse. Do not rely on this model."))
    if X.isna().mean().max() > .3: risks.append(("Medium", "A feature is over 30% missing."))
    imp = permutation_importance(model, Xte, yte, scoring=score, n_repeats=5, random_state=SEED)
    importance = sorted(zip(X.columns, imp.importances_mean.tolist()), key=lambda t: -t[1])[:10]
    bundle = {"model": model, "features": list(X), "numeric": num, "target": target,
              "ranges": {c: (float(Xtr[c].min()), float(Xtr[c].max())) for c in num},
              "categories": {c: set(Xtr[c].dropna()) for c in cat}}
    bundle["background"] = prep_sample = model.named_steps["prep"].transform(Xtr.sample(min(40, len(Xtr)), random_state=SEED))
    report = {"tuning": tuning, "task": task, "target": target, "best": best["model"], "results": results,
              "notes": notes, "risks": risks, "importance": importance, "rows": len(data)}
    if clf:
        labels = sorted(y.unique().tolist())
        report["confusion"] = {"labels": labels, "matrix": m.confusion_matrix(yte, model.predict(Xte), labels=labels).tolist()}
    try:
        names, values = extra.explain(bundle, Xte.head(20))
        report["shap"] = sorted(zip(names, np.abs(values).mean(axis=0).tolist()), key=lambda t: -t[1])[:10]
    except Exception as e:
        notes.append(f"SHAP unavailable: {e}")
    return bundle, report

def predict(bundle, df):
    missing = [c for c in bundle["features"] if c not in df]
    if missing: raise ValueError("Missing columns: " + ", ".join(missing))
    X, warns = df[bundle["features"]].copy(), []
    for c in bundle["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        lo, hi = bundle["ranges"][c]; n = int(((X[c] < lo) | (X[c] > hi)).sum())
        if n: warns.append(f"{c}: {n} values outside the training range.")
    for c, known in bundle["categories"].items():
        X[c] = X[c].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
        n = int((X[c].notna() & ~X[c].isin(known)).sum())
        if n: warns.append(f"{c}: {n} values never seen in training.")
    bundle["last_X"] = X
    out = df.copy(); out["prediction"] = bundle["model"].predict(X)
    return out, warns
