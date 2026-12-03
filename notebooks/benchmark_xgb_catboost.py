from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "train_features_v3.csv"
TEST_PATH = PROJECT_DIR / "test_features_v3.csv"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_PATH = PROJECT_DIR / "model_comparison_random_search.csv"
PREDS_DIR = PROJECT_DIR / "test_predictions"
THRESHOLD_GRID = np.linspace(0.01, 0.95, 189)
RECALL_FLOOR = 0.75
HORIZONS = [1, 2, 3]
VAL_CUTOFF = pd.Timestamp("2025-01-01")
NON_FEATURE_COLS = [
    "No",
    "year",
    "month",
    "day",
    "hour",
    "wd",
    "datetime",
    "spike_t+1",
    "spike_t+2",
    "spike_t+3",
]

MODELS_DIR.mkdir(exist_ok=True)
PREDS_DIR.mkdir(exist_ok=True)


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def prep_xy_lgb(df: pd.DataFrame, target_col: str):
    feature_cols = get_feature_cols(df)
    X = df[feature_cols].copy()
    X["station"] = X["station"].astype("category")
    y = df[target_col].astype(int).reset_index(drop=True)
    return X.reset_index(drop=True), y


def prep_xy_ohe(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str):
    numeric_cols = [c for c in get_feature_cols(train_df) if c != "station"]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_station = enc.fit_transform(train_df[["station"]])
    val_station = enc.transform(val_df[["station"]])
    test_station = enc.transform(test_df[["station"]])
    station_cols = [f"station_{v}" for v in enc.categories_[0]]

    def build_x(d, sta_arr):
        return pd.concat(
            [
                d[numeric_cols].reset_index(drop=True),
                pd.DataFrame(sta_arr, columns=station_cols),
            ],
            axis=1,
        )

    return (
        build_x(train_df, train_station),
        train_df[target_col].astype(int).reset_index(drop=True),
        build_x(val_df, val_station),
        val_df[target_col].astype(int).reset_index(drop=True),
        build_x(test_df, test_station),
        test_df[target_col].astype(int).reset_index(drop=True),
        list(enc.categories_[0]),
    )


def get_best_threshold(y_true, y_proba, thresholds=None):
    if thresholds is None:
        thresholds = THRESHOLD_GRID

    best_threshold = 0.5
    best_f1 = -1.0
    best_recall = -1.0
    best_precision = -1.0
    best_score = -1.0

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)

        if recall < RECALL_FLOOR:
            continue

        score = (0.7 * f1) + (0.3 * recall)
        if score > best_score or (np.isclose(score, best_score) and f1 > best_f1):
            best_threshold = float(thr)
            best_f1 = float(f1)
            best_recall = float(recall)
            best_precision = float(precision)
            best_score = float(score)

    if best_score < 0:
        for thr in thresholds:
            y_pred = (y_proba >= thr).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            if (f1 > best_f1) or (np.isclose(f1, best_f1) and recall > best_recall):
                best_threshold = float(thr)
                best_f1 = float(f1)
                best_recall = float(recall)
                best_precision = float(precision)

    return best_threshold, best_f1, best_recall, best_precision


def tune_and_evaluate(
    model_name: str,
    estimator,
    param_dist: dict,
    n_iter: int,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
):
    cv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    val_proba = best_model.predict_proba(X_val)[:, 1]
    best_thr, val_f1, val_recall, val_precision = get_best_threshold(y_val, val_proba)

    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

    metrics = {
        "model": model_name,
        "best_params": str(search.best_params_),
        "best_cv_ap": float(search.best_score_),
        "best_threshold": float(best_thr),
        "valid_f1": float(val_f1),
        "valid_recall": float(val_recall),
        "valid_precision": float(val_precision),
        "valid_pr_auc": float(average_precision_score(y_val, val_proba)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_proba)),
        "pr_auc": float(average_precision_score(y_test, test_proba)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
    return metrics, best_model, test_proba


def evaluate_horizon(horizon: int, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    target_col = f"spike_t+{horizon}"

    X_tr_ohe, y_tr_ohe, X_va_ohe, y_va_ohe, X_te_ohe, y_te_ohe, station_cats = prep_xy_ohe(
        train_df, val_df, test_df, target_col
    )
    X_tr_lgb, y_tr_lgb = prep_xy_lgb(train_df, target_col)
    X_va_lgb, y_va_lgb = prep_xy_lgb(val_df, target_col)
    X_te_lgb, y_te_lgb = prep_xy_lgb(test_df, target_col)

    rows = []

    xgb_est = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb_params = {
        "n_estimators": [400, 600, 900],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_m, xgb_model, xgb_proba = tune_and_evaluate(
        "XGBoost", xgb_est, xgb_params, 6, X_tr_ohe, y_tr_ohe, X_va_ohe, y_va_ohe, X_te_ohe, y_te_ohe
    )
    rows.append(xgb_m)
    joblib.dump(
        {
            "model": xgb_model,
            "threshold": xgb_m["best_threshold"],
            "feature_columns": list(X_tr_ohe.columns),
            "station_categories": station_cats,
        },
        MODELS_DIR / f"xgb_spike_t{horizon}.joblib",
    )

    lgb_est = lgb.LGBMClassifier(
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    lgb_params = {
        "n_estimators": [400, 700, 1000],
        "learning_rate": [0.01, 0.03, 0.05],
        "num_leaves": [31, 63, 80],
        "min_child_samples": [20, 40, 60],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    lgb_m, lgb_model, lgb_proba = tune_and_evaluate(
        "LightGBM", lgb_est, lgb_params, 6, X_tr_lgb, y_tr_lgb, X_va_lgb, y_va_lgb, X_te_lgb, y_te_lgb
    )
    rows.append(lgb_m)
    joblib.dump(lgb_model, MODELS_DIR / f"lgbm_spike_t{horizon}.joblib")

    cat_est = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=False,
        random_seed=42,
        auto_class_weights="Balanced",
        thread_count=-1,
        allow_writing_files=False,
    )
    cat_params = {
        "iterations": [400, 600, 800],
        "depth": [4, 6, 8],
        "learning_rate": [0.02, 0.04, 0.06],
        "l2_leaf_reg": [1, 3, 5],
    }
    cat_m, _, cat_proba = tune_and_evaluate(
        "CatBoost", cat_est, cat_params, 4, X_tr_ohe, y_tr_ohe, X_va_ohe, y_va_ohe, X_te_ohe, y_te_ohe
    )
    rows.append(cat_m)

    pd.DataFrame(
        {
            "y_true": y_te_ohe,
            "xgb_proba": xgb_proba,
            "lgb_proba": lgb_proba,
            "cat_proba": cat_proba,
        }
    ).to_csv(PREDS_DIR / f"test_proba_t{horizon}.csv", index=False)

    result = pd.DataFrame(rows)
    result.insert(0, "horizon", horizon)
    return result


def main():
    train_full = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    train_full["datetime"] = pd.to_datetime(train_full["datetime"])
    test_df["datetime"] = pd.to_datetime(test_df["datetime"])

    # Strictly chronological ordering across all stations
    train_full = train_full.sort_values(["datetime", "station"]).reset_index(drop=True)
    test_df = test_df.sort_values(["datetime", "station"]).reset_index(drop=True)

    train_df = train_full[train_full["datetime"] < VAL_CUTOFF].reset_index(drop=True)
    val_df = train_full[train_full["datetime"] >= VAL_CUTOFF].reset_index(drop=True)

    print(f"Train_sub: {len(train_df):,} ({train_df['datetime'].min()} -> {train_df['datetime'].max()})")
    print(f"Valid:     {len(val_df):,} ({val_df['datetime'].min()} -> {val_df['datetime'].max()})")
    print(f"Test:      {len(test_df):,} ({test_df['datetime'].min()} -> {test_df['datetime'].max()})")

    results = []
    for horizon in HORIZONS:
        print(f"\n=== Horizon t+{horizon}h ===", flush=True)
        res = evaluate_horizon(horizon, train_df, val_df, test_df)
        results.append(res)
        print(res[["horizon", "model", "best_threshold", "precision", "recall", "f1", "pr_auc", "roc_auc", "tp", "fp", "fn", "tn"]].round(4).to_string(index=False), flush=True)

    combined = pd.concat(results, ignore_index=True)
    cols = [
        "horizon",
        "model",
        "best_threshold",
        "valid_f1",
        "valid_recall",
        "valid_precision",
        "valid_pr_auc",
        "f1",
        "recall",
        "precision",
        "roc_auc",
        "pr_auc",
        "tp",
        "fp",
        "fn",
        "tn",
        "best_cv_ap",
        "best_params",
    ]
    combined = combined[cols].sort_values(["horizon", "f1"], ascending=[True, False]).reset_index(drop=True)
    combined.to_csv(RESULTS_PATH, index=False)
    combined[combined["model"] == "XGBoost"].to_csv(PROJECT_DIR / "model_results_xgboost.csv", index=False)
    print(f"\nSaved comparison results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
