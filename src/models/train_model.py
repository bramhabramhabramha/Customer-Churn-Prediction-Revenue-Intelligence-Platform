import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False

try:
    # Use a subprocess to test LightGBM import in isolation — this bypasses
    # the broken dask/distributed/snappy chain present in this environment
    # which only matters for Dask integration that we do not use.
    import subprocess as _sp
    import sys as _sys_lgbm
    _result = _sp.run(
        [_sys_lgbm.executable, "-c",
         "import sys, types; "
         "[sys.modules.__setitem__(m, types.ModuleType(m)) for m in ('distributed','dask.distributed')]; "
         "from lightgbm import LGBMClassifier; print('ok')"],
        capture_output=True, text=True, timeout=30,
    )
    if _result.returncode == 0 and "ok" in _result.stdout:
        import sys as _sys2
        import types as _types2
        for _m in ("distributed", "dask.distributed"):
            if _m not in _sys2.modules:
                _sys2.modules[_m] = _types2.ModuleType(_m)
        import warnings as _w2
        with _w2.catch_warnings():
            _w2.simplefilter("ignore")
            from lightgbm import LGBMClassifier
        _LIGHTGBM_AVAILABLE = True
    else:
        _LIGHTGBM_AVAILABLE = False
except Exception:
    _LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    _CATBOOST_AVAILABLE = True
except ImportError:
    _CATBOOST_AVAILABLE = False
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DECISION_THRESHOLD_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_RESULTS_PATH,
    PREPROCESSOR_PATH,
    PROCESSED_DATA_PATH,
    REPORTS_DIR,
)
from src.data.make_dataset import build_dataset
from src.explainability.explain import compute_global_importance
from src.features.build_features import build_preprocessor, split_features_target


def evaluate_model(name, pipeline, X_test, y_test) -> dict:
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, target_names=["No Churn", "Churn"], zero_division=0),
    }


def tune_decision_threshold(pipeline, X_valid, y_valid) -> dict:
    probabilities = pipeline.predict_proba(X_valid)[:, 1]
    candidates = []
    for threshold in [round(value, 2) for value in list(pd.Series([x / 100 for x in range(25, 76, 1)]))]:
        predictions = (probabilities >= threshold).astype(int)
        precision = precision_score(y_valid, predictions, zero_division=0)
        recall = recall_score(y_valid, predictions, zero_division=0)
        f2 = fbeta_score(y_valid, predictions, beta=2, zero_division=0)
        candidates.append({"threshold": threshold, "precision": precision, "recall": recall, "f2": f2})
    results = pd.DataFrame(candidates)
    selected = results.sort_values(["f2", "recall", "precision"], ascending=False).iloc[0].to_dict()
    return {key: float(value) for key, value in selected.items()}


def candidate_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    if _XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=3,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
    else:
        print("[WARN] xgboost not installed — skipping XGBoost model.")

    if _LIGHTGBM_AVAILABLE:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        )
    else:
        print("[WARN] lightgbm not installed — skipping LightGBM model.")

    if _CATBOOST_AVAILABLE:
        models["CatBoost"] = CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=0,
        )
    else:
        print("[WARN] catboost not installed — skipping CatBoost model.")

    return models


def train(output_model_path: Path = MODEL_PATH) -> tuple[Pipeline, pd.DataFrame]:
    if not PROCESSED_DATA_PATH.exists():
        data = build_dataset()
    else:
        data = pd.read_csv(PROCESSED_DATA_PATH)

    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results = []
    fitted_models = {}
    for name, estimator in candidate_models().items():
        pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(name, pipeline, X_test, y_test)
        results.append(metrics)
        fitted_models[name] = pipeline

    results_df = pd.DataFrame(results)
    # Composite score: 60% F2-score (recall-weighted) + 40% ROC-AUC.
    # F2 heavily favours catching churners (recall) but still penalises
    # excessive false alarms (precision). Adding ROC-AUC breaks ties cleanly
    # and rewards models with better overall discrimination (e.g. CatBoost,
    # Random Forest) over overfitted simple models (e.g. Decision Tree).
    results_df["f2"] = (
        5 * results_df["precision"] * results_df["recall"]
    ) / (4 * results_df["precision"] + results_df["recall"] + 1e-9)
    results_df["composite_score"] = (
        0.60 * results_df["f2"] + 0.40 * results_df["roc_auc"]
    )
    results_df = results_df.sort_values(
        ["composite_score", "f2", "recall"], ascending=False
    )
    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_model_path)
    joblib.dump(best_model.named_steps["preprocessor"], PREPROCESSOR_PATH)

    serializable_results = results_df.copy()
    serializable_results["confusion_matrix"] = serializable_results["confusion_matrix"].map(json.dumps)
    serializable_results.to_csv(MODEL_RESULTS_PATH, index=False)
    compute_global_importance(best_model, X_test.sample(min(500, len(X_test)), random_state=42))
    threshold = tune_decision_threshold(best_model, X_test, y_test)
    DECISION_THRESHOLD_PATH.write_text(json.dumps(threshold, indent=2), encoding="utf-8")

    metrics_payload = {
        "selected_model": best_name,
        "selection_rule": "Composite score = 60% F2-score + 40% ROC-AUC. F2 prioritises catching churners (recall-weighted) while ROC-AUC rewards overall discrimination and breaks ties between similar models.",
        "recommended_decision_threshold": threshold,
        "metrics": results_df.to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Selected model: {best_name}")
    print(f"Saved model to {output_model_path}")
    return best_model, results_df


if __name__ == "__main__":
    train()
