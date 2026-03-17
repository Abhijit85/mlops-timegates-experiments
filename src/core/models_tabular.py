
from typing import Dict, Any
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

def build_tabular_model(kind: str = "gradient_boosting", params: Dict[str, Any] = None):
    params = params or {}
    if kind in ("gradient_boosting", "xgboost"):
        if not HAS_XGBOOST:
            raise RuntimeError("XGBoost is not installed; add xgboost to your environment to use this model.")
        default_params = {
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "n_jobs": -1,
            "eval_metric": "logloss",
        }
        default_params.update(params)
        return XGBClassifier(**default_params)
    elif kind == "sklearn_gradient_boosting":
        return GradientBoostingClassifier(**params)
    elif kind == "random_forest":
        return RandomForestClassifier(**params)
    else:
        raise ValueError(f"Unknown tabular model kind: {kind}")

def fit_tabular_with_budget(clf, X_train, y_train, iters: int):
    # For scikit-learn models without explicit 'iterations', we emulate by limiting n_estimators when possible.
    if hasattr(clf, "n_estimators"):
        try:
            clf.set_params(n_estimators=max(1, iters))
        except Exception:
            pass
    clf.fit(X_train, y_train)
    return clf
