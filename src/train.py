"""Train, tune, evaluate and persist the best churn model.

Usage:  python -m src.train --data data/telco_churn.csv
"""
import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from src.business import best_threshold, net_benefit
from src.features import RAW_FEATURES, TARGET, clean_data
from src.pipeline import build_pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

SEED = 42
MODEL_PATH = Path("models/churn_model.joblib")
REPORT_DIR = Path("reports")

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "random_forest": (
        RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
        {"model__n_estimators": [200, 400],
         "model__max_depth": [6, 10, None],
         "model__min_samples_leaf": [1, 5]},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {"model__n_estimators": [100, 200],
         "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [2, 3]},
    ),
}


def load_data(path: str):
    df = clean_data(pd.read_csv(path))
    log.info("Loaded %d rows | churn rate %.1f%% | missing values:\n%s",
             len(df), 100 * df[TARGET].mean(), df.isna().sum()[lambda s: s > 0].to_string())
    return df[RAW_FEATURES], df[TARGET]


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "threshold": threshold,
        "net_benefit": net_benefit(y_true, pred),
    }


def plot_curves(y_test, test_probas: dict) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    for name, proba in test_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
        ax_pr.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax_pr.set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision")
    ax_roc.legend(); ax_pr.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_curves.png", dpi=150)


def main(data_path: str) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, fitted, test_probas = {}, {}, {}
    for name, (model, grid) in CANDIDATES.items():
        log.info("Tuning %s ...", name)
        search = GridSearchCV(build_pipeline(model), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)

        # Out-of-fold probabilities -> choose threshold WITHOUT touching the test set
        oof = cross_val_predict(search.best_estimator_, X_train, y_train,
                                cv=cv, method="predict_proba")[:, 1]
        threshold, oof_benefit = best_threshold(y_train, oof)

        test_proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        results[name] = {
            "best_params": search.best_params_,
            "cv_roc_auc": search.best_score_,
            "cv_net_benefit": oof_benefit,
            "test": evaluate(y_test, test_proba, threshold),
        }
        fitted[name], test_probas[name] = search.best_estimator_, test_proba
        log.info("%s | CV AUC %.4f | test AUC %.4f | test net benefit %.0f",
                 name, search.best_score_, results[name]["test"]["roc_auc"],
                 results[name]["test"]["net_benefit"])

    # Model selection: highest cross-validated business value (test set stays untouched)
    best_name = max(results, key=lambda n: results[n]["cv_net_benefit"])
    log.info("Selected model: %s", best_name)

    joblib.dump({
        "pipeline": fitted[best_name],
        "threshold": results[best_name]["test"]["threshold"],
        "model_name": best_name,
        "metrics": results[best_name]["test"],
    }, MODEL_PATH)

    summary = {"selected_model": best_name, "results": results}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    plot_curves(y_test, test_probas)

    table = pd.DataFrame({n: {"CV AUC": r["cv_roc_auc"], **{f"test {k}": v for k, v in r["test"].items()}}
                          for n, r in results.items()}).T.round(3)
    print("\n", table.to_string(), f"\n\nBest model: {best_name} -> saved to {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/telco_churn.csv")
    main(parser.parse_args().data)
