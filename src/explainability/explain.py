import pandas as pd

from src.config import FEATURE_IMPORTANCE_PATH


def _extract_estimator(pipeline):
    return pipeline.named_steps["model"]


def compute_global_importance(pipeline, sample: pd.DataFrame | None = None) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = _extract_estimator(pipeline)
    feature_names = preprocessor.get_feature_names_out()

    if sample is not None:
        shap_importance = compute_shap_importance(pipeline, sample, feature_names)
        if shap_importance is not None:
            FEATURE_IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
            shap_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
            return shap_importance

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        method = "feature_importance"
    elif hasattr(model, "coef_"):
        values = abs(model.coef_[0])
        method = "absolute_coefficient"
    else:
        values = [0.0] * len(feature_names)
        method = "not_available"

    importance = pd.DataFrame({"feature": feature_names, "importance": values, "method": method})
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    FEATURE_IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    return importance


def compute_shap_importance(pipeline, sample: pd.DataFrame, feature_names) -> pd.DataFrame | None:
    try:
        import numpy as np
        import shap
    except Exception:
        return None

    preprocessor = pipeline.named_steps["preprocessor"]
    model = _extract_estimator(pipeline)
    transformed = preprocessor.transform(sample)

    try:
        if hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, transformed)
            values = explainer.shap_values(transformed)
        elif hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(transformed)
        else:
            return None
    except Exception:
        return None

    if isinstance(values, list):
        values = values[-1]
    if getattr(values, "ndim", 0) == 3:
        values = values[:, :, -1]
    mean_abs_values = np.abs(values).mean(axis=0)
    importance = pd.DataFrame({"feature": feature_names, "importance": mean_abs_values, "method": "mean_abs_shap"})
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def explain_customer(pipeline, row: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = _extract_estimator(pipeline)
    transformed = preprocessor.transform(row)
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "coef_"):
        scores = transformed[0] * model.coef_[0]
    elif hasattr(model, "feature_importances_"):
        scores = transformed[0] * model.feature_importances_
    else:
        scores = [0.0] * len(feature_names)

    explanation = pd.DataFrame({"feature": feature_names, "contribution": scores})
    explanation["abs_contribution"] = explanation["contribution"].abs()
    return explanation.sort_values("abs_contribution", ascending=False).head(top_n)
