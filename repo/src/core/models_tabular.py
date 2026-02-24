
from typing import Dict, Any
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

def build_tabular_model(kind: str = "gradient_boosting", params: Dict[str, Any] = None):
    params = params or {}
    if kind == "gradient_boosting":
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
