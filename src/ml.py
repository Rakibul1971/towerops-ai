"""Module 4 - machine learning on the warehouse.

1. Regression:      next month's energy_cost_bdt per site
                    (LinearRegression baseline vs RandomForestRegressor)
2. Classification:  will the site breach SLA (uptime < 99.5%) next month?
                    (LogisticRegression vs RandomForest vs GradientBoosting,
                    class imbalance handled, best model tuned with GridSearchCV)
3. Clustering:      K-Means on site profiles, k chosen by silhouette score

Each row is one site in month t; features use data up to month t and the
target is month t+1. Split is time-based on the *target* month:
train = Feb-Sep 2025, test = Oct-Dec 2025. Model selection and tuning use
TimeSeriesSplit cross-validation inside the training period only, so the
test months are never seen until the final evaluation.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering, works on servers and Windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,  # noqa: E402
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, f1_score, mean_absolute_error,  # noqa: E402
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

TEST_MONTHS: list = ["2025-10", "2025-11", "2025-12"]
CAT_COLS: list = ["division", "power_source", "tower_type"]
MONTHLY_COLS: list = ["energy_cost_bdt", "diesel_litres", "dg_run_hours", "grid_kwh",
                      "outage_minutes", "alarm_count", "uptime_pct"]
RISK_BANDS: tuple = ((0.66, "High"), (0.33, "Med"), (0.0, "Low"))


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------
def load_panel(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per site-month with site attributes and monthly facts."""
    q = """
        SELECT s.site_id, s.division, s.power_source, s.tower_type, s.commissioned_date,
               e.month, e.energy_cost_bdt, e.diesel_litres, e.dg_run_hours, e.grid_kwh,
               o.outage_minutes, o.alarm_count, o.uptime_pct, n.tenant_count
        FROM dim_site s
        JOIN fact_energy e ON e.site_id = s.site_id
        JOIN fact_outage o ON o.site_id = s.site_id AND o.month = e.month
        JOIN (SELECT site_id, COUNT(*) AS tenant_count FROM fact_contract GROUP BY site_id) n
             ON n.site_id = s.site_id
        ORDER BY s.site_id, e.month
    """
    return pd.read_sql_query(q, conn)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add lag/rolling features and next-month targets.

    For each site and month t:
      * current values (month t) and lag-1 values (month t-1)
      * 3-month rolling mean of outage minutes and energy cost
      * target_month_num (season of the month being predicted)
      * targets: next_energy_cost, next_breach (uptime_{t+1} < 99.5%)
    """
    df = panel.sort_values(["site_id", "month"]).copy()
    g = df.groupby("site_id")
    for c in MONTHLY_COLS:
        df[f"{c}_lag1"] = g[c].shift(1)
    df["outage_roll3"] = g["outage_minutes"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["energy_roll3"] = g["energy_cost_bdt"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["breach_count_to_date"] = g["uptime_pct"].transform(
        lambda s: (s < config.SLA_UPTIME_TARGET).cumsum())

    df["target_month"] = g["month"].shift(-1)
    df["next_energy_cost"] = g["energy_cost_bdt"].shift(-1)
    df["next_breach"] = (g["uptime_pct"].shift(-1) < config.SLA_UPTIME_TARGET).astype(float)
    df.loc[df["target_month"].isna(), "next_breach"] = np.nan

    ref_month = pd.to_datetime(df["month"] + "-01")
    df["site_age_years"] = ((ref_month - pd.to_datetime(df["commissioned_date"])).dt.days / 365.25).round(2)
    df["target_month_num"] = pd.to_datetime(df["month"] + "-01").dt.month % 12 + 1
    df = pd.get_dummies(df, columns=CAT_COLS, prefix=CAT_COLS, dtype=float)
    return df


def feature_columns(df: pd.DataFrame) -> list:
    """All model inputs (everything except ids, dates and targets)."""
    exclude = {"site_id", "month", "commissioned_date", "target_month",
               "next_energy_cost", "next_breach"}
    return [c for c in df.columns if c not in exclude]


def time_split(df: pd.DataFrame) -> tuple:
    """Split labelled rows by target month: train Feb-Sep, test Oct-Dec."""
    labelled = df.dropna(subset=["target_month", "energy_cost_bdt_lag1"])
    labelled = labelled.sort_values(["target_month", "site_id"]).reset_index(drop=True)
    test_mask = labelled["target_month"].isin(TEST_MONTHS)
    return labelled[~test_mask].reset_index(drop=True), labelled[test_mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# 1. Regression
# --------------------------------------------------------------------------
def run_regression(train: pd.DataFrame, test: pd.DataFrame, feats: list) -> dict:
    """Predict next month's energy cost; compare a linear baseline with a forest."""
    models = {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                       random_state=config.SEED, n_jobs=-1),
    }
    y_tr, y_te = train["next_energy_cost"], test["next_energy_cost"]
    results, preds = {}, {}
    for name, model in models.items():
        model.fit(train[feats], y_tr)
        p = model.predict(test[feats])
        preds[name] = p
        results[name] = {
            "MAE": round(float(mean_absolute_error(y_te, p)), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_te, p))), 2),
            "R2": round(float(r2_score(y_te, p)), 4),
        }

    best = min(results, key=lambda k: results[k]["MAE"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_te / 1000, preds[best] / 1000, s=10, alpha=0.5)
    lim = [0, max(y_te.max(), preds[best].max()) / 1000 * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlabel="Actual energy cost (k BDT)", ylabel="Predicted (k BDT)",
           title=f"Next-month energy cost - {best} (test Oct-Dec)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "energy_actual_vs_predicted.png", dpi=120)
    plt.close(fig)
    return {"models": results, "best_model": best}


# --------------------------------------------------------------------------
# 2. Classification
# --------------------------------------------------------------------------
def _fit(model, X: pd.DataFrame, y: pd.Series):
    """Fit, using balanced sample weights for models without class_weight."""
    if isinstance(model, GradientBoostingClassifier):
        return model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def _class_metrics(y: pd.Series, proba: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y, proba)), 4),
    }


def run_classification(train: pd.DataFrame, test: pd.DataFrame, feats: list) -> tuple:
    """Compare three classifiers, tune the best, evaluate on the test months."""
    X_tr, y_tr = train[feats], train["next_breach"].astype(int)
    X_te, y_te = test[feats], test["next_breach"].astype(int)
    cv = TimeSeriesSplit(n_splits=4)  # rows are sorted by target month

    candidates = {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000,
                                                 random_state=config.SEED)),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=config.SEED, n_jobs=-1),
        "GradientBoostingClassifier": GradientBoostingClassifier(random_state=config.SEED),
    }

    results, cv_scores = {}, {}
    for name, model in candidates.items():
        fit_params = ({"sample_weight": compute_sample_weight("balanced", y_tr)}
                      if name == "GradientBoostingClassifier" else None)
        cv_scores[name] = round(float(cross_val_score(
            model, X_tr, y_tr, cv=cv, scoring="roc_auc", params=fit_params).mean()), 4)
        _fit(model, X_tr, y_tr)
        results[name] = {"cv_roc_auc_train": cv_scores[name],
                         **_class_metrics(y_te, model.predict_proba(X_te)[:, 1])}

    best_name = max(cv_scores, key=cv_scores.get)
    grids = {
        "LogisticRegression": {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
        "RandomForestClassifier": {"n_estimators": [200, 400], "max_depth": [None, 8],
                                   "min_samples_leaf": [3, 10]},
        "GradientBoostingClassifier": {"n_estimators": [100, 200], "max_depth": [2, 3],
                                       "learning_rate": [0.05, 0.1]},
    }
    search = GridSearchCV(candidates[best_name], grids[best_name], cv=cv,
                          scoring="roc_auc", n_jobs=-1)
    if best_name == "GradientBoostingClassifier":
        search.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    else:
        search.fit(X_tr, y_tr)
    tuned = search.best_estimator_
    proba_te = tuned.predict_proba(X_te)[:, 1]
    tuned_metrics = _class_metrics(y_te, proba_te)

    _plot_confusion(y_te, (proba_te >= 0.5).astype(int), best_name)
    _plot_importance(tuned, feats, X_te, y_te, best_name)

    summary = {
        "models": results,
        "selected_by": "mean ROC-AUC, TimeSeriesSplit CV on training months",
        "best_model": best_name,
        "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
        "tuned_test_metrics": tuned_metrics,
        "test_positive_rate": round(float(y_te.mean()), 4),
    }
    return summary, tuned, best_name


def _plot_confusion(y_true: pd.Series, y_pred: np.ndarray, name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["No breach", "Breach"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"SLA breach next month - {name} (tuned)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)


def _plot_importance(model, feats: list, X: pd.DataFrame, y: pd.Series, name: str) -> None:
    """Tree models: impurity importance. Linear model: |standardised coefficient|."""
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=feats)
        label = "Feature importance"
    else:
        imp = pd.Series(np.abs(model[-1].coef_[0]), index=feats)
        label = "|Standardised coefficient|"
    top = imp.sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#2b6cb0")
    ax.set(xlabel=label, title=f"Top drivers of SLA breach - {name}")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)


def risk_band(p: float) -> str:
    """Map a breach probability to High / Med / Low."""
    for cut, band in RISK_BANDS:
        if p >= cut:
            return band
    return "Low"


def score_outage_risk(model, feats: list, features: pd.DataFrame, labelled: pd.DataFrame) -> pd.DataFrame:
    """Refit the tuned model on all labelled months and score next month (Jan 2026)."""
    y = labelled["next_breach"].astype(int)
    _fit(model, labelled[feats], y)
    latest = features[features["month"] == config.MONTHS[-1]]
    proba = model.predict_proba(latest[feats])[:, 1]
    out = pd.DataFrame({"site_id": latest["site_id"].values,
                        "risk_probability": np.round(proba, 4)})
    out["risk_band"] = out["risk_probability"].map(risk_band)
    return out.sort_values("risk_probability", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Clustering
# --------------------------------------------------------------------------
PROFILE_COLS: list = ["avg_energy_cost", "avg_diesel_litres", "avg_outage_minutes", "tenant_count"]


def site_profiles(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per site: yearly averages used for clustering."""
    return (panel.groupby("site_id")
            .agg(avg_energy_cost=("energy_cost_bdt", "mean"),
                 avg_diesel_litres=("diesel_litres", "mean"),
                 avg_outage_minutes=("outage_minutes", "mean"),
                 tenant_count=("tenant_count", "first"),
                 power_source=("power_source", "first"))
            .reset_index())


def label_cluster(z: pd.Series) -> str:
    """Human-readable name from a centroid's z-scores (0 = portfolio average)."""
    cost_high = z["avg_energy_cost"] > 0.5 or z["avg_diesel_litres"] > 0.5
    outage_high = z["avg_outage_minutes"] > 0.5
    if cost_high and outage_high:
        return "High-cost, outage-prone DG sites"
    if cost_high:
        return "High-cost DG sites"
    if outage_high:
        return "Outage-prone sites"
    if z["tenant_count"] > 0.5:
        return "Low-cost multi-tenant sites"
    if z["tenant_count"] < -0.5:
        return "Low-cost single-tenant sites"
    return "Stable average sites"


def run_clustering(panel: pd.DataFrame) -> tuple:
    """K-Means on scaled site profiles; k in 2..6 chosen by silhouette."""
    prof = site_profiles(panel)
    X = StandardScaler().fit_transform(prof[PROFILE_COLS])
    sil = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit_predict(X)
        sil[k] = round(float(silhouette_score(X, labels)), 4)
    best_k = max(sil, key=sil.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=config.SEED).fit(X)
    prof["cluster"] = km.labels_

    centroids_z = pd.DataFrame(km.cluster_centers_, columns=PROFILE_COLS)
    names = [label_cluster(centroids_z.loc[i]) for i in range(best_k)]
    seen: dict = {}
    for i, n in enumerate(names):  # keep labels unique if two centroids look alike
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n} ({seen[n]})"
    prof["cluster_label"] = prof["cluster"].map(dict(enumerate(names)))

    fig, ax = plt.subplots(figsize=(7, 5))
    for c, grp in prof.groupby("cluster_label"):
        ax.scatter(grp["avg_energy_cost"] / 1000, grp["avg_outage_minutes"], s=18 + 10 * grp["tenant_count"],
                   alpha=0.7, label=f"{c} (n={len(grp)})")
    ax.set(xlabel="Avg monthly energy cost (k BDT)", ylabel="Avg monthly outage minutes",
           title=f"Site clusters (K-Means, k={best_k})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "site_clusters.png", dpi=120)
    plt.close(fig)

    centroids = prof.groupby("cluster_label")[PROFILE_COLS].mean().round(1)
    centroids["sites"] = prof.groupby("cluster_label").size()
    summary = {"silhouette_by_k": {str(k): v for k, v in sil.items()}, "best_k": best_k,
               "clusters": centroids.reset_index().to_dict(orient="records")}
    out = prof[["site_id", "cluster", "cluster_label"] + PROFILE_COLS].round(2)
    return summary, out


# --------------------------------------------------------------------------
def print_summary(m: dict) -> None:
    """Pretty-print the headline metrics."""
    print("[ml] regression (test Oct-Dec, next-month energy cost, BDT)")
    for name, r in m["regression"]["models"].items():
        print(f"     {name:<28} MAE={r['MAE']:>10,.0f}  RMSE={r['RMSE']:>10,.0f}  R2={r['R2']:.3f}")
    print("[ml] classification (test Oct-Dec, SLA breach next month)")
    for name, r in m["classification"]["models"].items():
        print(f"     {name:<28} P={r['precision']:.3f} R={r['recall']:.3f} "
              f"F1={r['F1']:.3f} AUC={r['ROC_AUC']:.3f} (CV AUC {r['cv_roc_auc_train']:.3f})")
    t = m["classification"]["tuned_test_metrics"]
    print(f"     tuned {m['classification']['best_model']:<22} P={t['precision']:.3f} "
          f"R={t['recall']:.3f} F1={t['F1']:.3f} AUC={t['ROC_AUC']:.3f}")
    c = m["clustering"]
    print(f"[ml] clustering best k={c['best_k']} silhouette={c['silhouette_by_k'][str(c['best_k'])]}")


def main() -> dict:
    """Train all models, export predictions and metrics."""
    config.ensure_dirs()
    with sqlite3.connect(config.DB_PATH) as conn:
        panel = load_panel(conn)
    features = build_features(panel)
    feats = feature_columns(features)
    train, test = time_split(features)

    reg = run_regression(train, test, feats)
    clf, tuned_model, _ = run_classification(train, test, feats)
    labelled = pd.concat([train, test], ignore_index=True)
    risk = score_outage_risk(tuned_model, feats, features, labelled)
    risk.to_csv(config.OUTPUT_DIR / "outage_risk.csv", index=False)
    clu, clusters = run_clustering(panel)
    clusters.to_csv(config.OUTPUT_DIR / "site_clusters.csv", index=False)

    metrics = {
        "split": {"train_target_months": sorted(train["target_month"].unique().tolist()),
                  "test_target_months": TEST_MONTHS,
                  "train_rows": len(train), "test_rows": len(test), "n_features": len(feats)},
        "regression": reg,
        "classification": clf,
        "clustering": clu,
        "outage_risk_bands": risk["risk_band"].value_counts().to_dict(),
    }
    with open(config.OUTPUT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print_summary(metrics)
    return metrics


if __name__ == "__main__":
    main()
