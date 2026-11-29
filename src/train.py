"""Step 3 - Model building with experiment tracking.

Loads the train/test splits (downloaded from the previous job's workflow artifact),
tunes several tree-based models with GridSearchCV, logs every run to MLflow, evaluates
on the hold-out test set and saves the best model to models/ so the pipeline can commit it.
"""
import json
import time
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (FEATURES, METADATA_FILE, MLFLOW_EXPERIMENT, MLFLOW_URI, MODEL_DIR, MODEL_FILE,
                    RANDOM_STATE, ROOT, TARGET, TEST_FILE, TRAIN_FILE)

RS = RANDOM_STATE
# Model + hyper-parameter grids (kept compact so the CI job finishes in a few minutes)
CANDIDATES = {
    "DecisionTree": (DecisionTreeClassifier(random_state=RS),
                     {"max_depth": [4, 6, 8], "min_samples_leaf": [20, 50], "class_weight": [None, "balanced"]}),
    "Bagging": (BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=8, random_state=RS), random_state=RS, n_jobs=-1),
                {"n_estimators": [50, 100], "max_samples": [0.5, 0.8]}),
    "RandomForest": (RandomForestClassifier(random_state=RS, n_jobs=-1),
                     {"n_estimators": [200], "max_depth": [8, 12], "min_samples_leaf": [10, 30],
                      "class_weight": [None, "balanced"]}),
    "AdaBoost": (AdaBoostClassifier(random_state=RS),
                 {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1, 0.5]}),
    "GradientBoosting": (GradientBoostingClassifier(random_state=RS),
                         {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}),
    "XGBoost": (XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=-1),
                {"n_estimators": [200, 400], "learning_rate": [0.03, 0.1], "max_depth": [3, 4],
                 "subsample": [0.8]}),
}
SELECTION_METRIC = "roc_auc"   # threshold-independent; accuracy/F1 alone are misleading here (63% faulty)


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred),
            "precision_faulty": precision_score(y, pred, zero_division=0),
            "recall_faulty": recall_score(y, pred),
            "f1_faulty": f1_score(y, pred),
            "recall_normal": recall_score(y, pred, pos_label=0),
            "f1_macro": f1_score(y, pred, average="macro"),
            "roc_auc": roc_auc_score(y, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
    train, test = pd.read_csv(TRAIN_FILE), pd.read_csv(TEST_FILE)
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
    print(f"[train] Train {X_tr.shape} | Test {X_te.shape}")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    results, fitted = [], {}

    # Reference point: always predicting the majority class ("faulty")
    with mlflow.start_run(run_name="Baseline_MajorityClass"):
        base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        m = evaluate(base, X_te, y_te)
        mlflow.log_param("model", "DummyClassifier(most_frequent)")
        mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
        results.append({"model": "Baseline (always faulty)", "cv_roc_auc": 0.5, **m, "train_seconds": 0.0})

    for name, (estimator, grid) in CANDIDATES.items():
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            search = GridSearchCV(estimator, grid, scoring=SELECTION_METRIC, cv=cv, n_jobs=-1)
            search.fit(X_tr, y_tr)
            secs = time.time() - t0
            m = evaluate(search.best_estimator_, X_te, y_te)

            mlflow.log_param("model", name)
            mlflow.log_param("param_grid", json.dumps(grid, default=str))
            mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
            mlflow.log_metric(f"cv_{SELECTION_METRIC}", search.best_score_)
            mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
            mlflow.log_metric("train_seconds", secs)
            # every grid combination is logged as a nested run (full tuning history)
            for i, params in enumerate(search.cv_results_["params"]):
                with mlflow.start_run(run_name=f"{name}_trial_{i}", nested=True):
                    mlflow.log_params(params)
                    mlflow.log_metric(f"cv_{SELECTION_METRIC}", search.cv_results_["mean_test_score"][i])

            fitted[name] = search
            results.append({"model": name, "cv_roc_auc": search.best_score_, **m, "train_seconds": secs})
            print(f"[train] {name:<17} CV AUC={search.best_score_:.4f} | test AUC={m['roc_auc']:.4f} "
                  f"acc={m['accuracy']:.3f} recall_faulty={m['recall_faulty']:.3f} ({secs:.0f}s)")

    table = pd.DataFrame(results).sort_values("cv_roc_auc", ascending=False)
    (ROOT / "reports").mkdir(exist_ok=True)
    table.round(4).to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    best_name = max(fitted, key=lambda n: fitted[n].best_score_)        # chosen on CV, not on test
    best = fitted[best_name]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best.best_estimator_, MODEL_FILE)
    best_row = table[table["model"] == best_name].iloc[0].to_dict()
    metadata = {"model_name": best_name, "best_params": best.best_params_, "features": FEATURES,
                "target": TARGET, "positive_class": "1 = faulty / needs maintenance",
                "selection_metric": f"cv_{SELECTION_METRIC}", "decision_threshold": 0.5,
                "test_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best_row.items()
                                 if k not in ("model",)},
                "sklearn_version": sklearn.__version__,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    METADATA_FILE.write_text(json.dumps(metadata, indent=2, default=str))

    with mlflow.start_run(run_name=f"BEST_{best_name}"):
        mlflow.log_params({"selected_model": best_name, **{f"best_{k}": v for k, v in best.best_params_.items()}})
        mlflow.log_metrics({f"test_{k}": v for k, v in best_row.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(MODEL_FILE))
        mlflow.log_artifact(str(METADATA_FILE))

    print("\n[train] Model comparison (sorted by CV ROC-AUC):")
    print(table[["model", "cv_roc_auc", "roc_auc", "accuracy", "recall_faulty", "recall_normal",
                 "f1_macro"]].round(4).to_string(index=False))
    print(f"\n[train] Best model: {best_name} -> saved to {MODEL_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
