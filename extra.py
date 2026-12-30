import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

GRIDS = {"Ridge": {"alpha": [.1, 1, 10]}, "Lasso": {"alpha": [.01, .1, 1, 10]},
  "Logistic regression": {"C": [.1, 1, 10]}, "Decision tree": {"max_depth": [3, 5, 8], "min_samples_leaf": [1, 5]},
  "Random forest": {"max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 6]},
  "Gradient boosting": {"learning_rate": [.03, .1, .2], "max_depth": [2, 3]},
  "SVM": {"C": [.1, 1, 10], "gamma": ["scale", .1]}, "SVR": {"C": [1, 10, 100], "gamma": ["scale", .1]},
  "KNN": {"n_neighbors": [3, 5, 9], "weights": ["uniform", "distance"]}}

def tune(pipe, name, mode, n_iter, cv, score, X, y):
    grid = {f"model__{k}": v for k, v in GRIDS[name].items()}
    if mode == "grid":
        search = GridSearchCV(pipe, grid, cv=cv, scoring=score)
    else:
        total = int(np.prod([len(v) for v in grid.values()]))
        search = RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, total), cv=cv, scoring=score, random_state=42)
    return search.fit(X, y)

def explain(bundle, X):
    """SHAP value of each original feature, one row per row of X."""
    import shap
    pipe = bundle["model"]; prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = prep.transform(X)
    f = (model.predict_proba if hasattr(model, "predict_proba") else
         model.decision_function if hasattr(model, "decision_function") else model.predict)
    ex = shap.Explainer(f, bundle["background"], algorithm="permutation", seed=42)
    v = ex(Z, max_evals=max(300, 2 * Z.shape[1] + 1), silent=True).values
    if v.ndim == 3:   # one column per class: explain the predicted class
        classes = list(model.classes_)
        v = np.array([v[i, :, classes.index(p)] for i, p in enumerate(model.predict(Z))])
    elif hasattr(model, "classes_"):   # binary margin: point towards the predicted class
        v = v * np.where(model.predict(Z) == model.classes_[1], 1, -1)[:, None]
    sizes = [1] * len(bundle["numeric"])
    if bundle["categories"]:
        enc = prep.named_transformers_["cat"].named_steps["code"]
        for cats, rare in zip(enc.categories_, enc.infrequent_categories_):
            sizes.append(len(cats) - (len(rare) - 1 if rare is not None else 0))
    names = bundle["numeric"] + list(bundle["categories"])
    parts = np.split(v, np.cumsum(sizes)[:-1], axis=1)
    return names, np.column_stack([p.sum(axis=1) for p in parts])
