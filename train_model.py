"""
Pelatihan model prediksi lapse polis.
Disusun oleh: Muhammad Zidane Alhalita

Menghasilkan (di folder artifacts/):
  - scored_policies.csv : data polis + probabilitas lapse (out-of-fold), premium at risk, tier risiko
  - metrics.json        : ROC-AUC, kurva ROC, feature importance, lift per desil, estimasi efek kontak
  - model.joblib        : model final (dilatih pada seluruh data) untuk scoring polis baru

Jalankan:  python train_model.py
"""
import json
import os
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "proyek1_retention.csv")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
SEED = 42

CAT_COLS = ["product_line", "region", "channel", "payment_method"]
NUM_COLS = [
    "customer_age",
    "customer_tenure_years",
    "products_held",
    "annual_premium",
    "premium_change_pct",
    "discount_pct",
    "claims_last_year",
    "avg_claim_settlement_days",
    "complaints_last_year",
    "contacted_before_renewal",
]
FEATURES = CAT_COLS + NUM_COLS

FEATURE_LABELS = {
    "product_line": "Lini produk",
    "region": "Wilayah",
    "channel": "Channel",
    "payment_method": "Metode pembayaran",
    "customer_age": "Usia nasabah",
    "customer_tenure_years": "Lama menjadi nasabah",
    "products_held": "Jumlah produk dimiliki",
    "annual_premium": "Premi tahunan",
    "premium_change_pct": "Perubahan premi (%)",
    "discount_pct": "Diskon (%)",
    "claims_last_year": "Jumlah klaim tahun lalu",
    "avg_claim_settlement_days": "Rata-rata hari penyelesaian klaim",
    "complaints_last_year": "Jumlah keluhan",
    "contacted_before_renewal": "Dihubungi sebelum renewal",
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["renewal_date"])
    df["contacted_before_renewal"] = df["contacted_before_renewal"].astype(int)
    df["lapse"] = 1 - df["renewed"]
    return df


def make_challenger() -> Pipeline:
    """Pembanding: gradient boosting (HistGradientBoosting) dengan ordinal encoding."""
    pre = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    dtype=float,
                ),
                CAT_COLS,
            )
        ],
        remainder="passthrough",
    )
    mask = [True] * len(CAT_COLS) + [False] * len(NUM_COLS)
    clf = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=250,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=mask,
        random_state=SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def make_model() -> Pipeline:
    """Model utama: regresi logistik (CV AUC terbaik dari beberapa kandidat; mudah dijelaskan)."""
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            (
                "num",
                Pipeline(
                    [
                        # kosong = tidak ada klaim -> 0 hari
                        ("imp", SimpleImputer(strategy="constant", fill_value=0)),
                        ("sc", StandardScaler()),
                    ]
                ),
                NUM_COLS,
            ),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def risk_flags(df: pd.DataFrame) -> pd.Series:
    """Indikator risiko berbasis aturan (bukan atribusi model) untuk membantu tim retensi."""
    rules = [
        (df["premium_change_pct"] >= 10, "Kenaikan premi ≥10%"),
        (df["complaints_last_year"] >= 1, "Ada keluhan"),
        (df["payment_method"] == "Cash via agent", "Bayar tunai via agen"),
        (df["contacted_before_renewal"] == 0, "Belum dihubungi"),
        (df["customer_tenure_years"] < 1, "Nasabah baru (<1 th)"),
        (df["avg_claim_settlement_days"].fillna(0) >= 30, "Klaim lambat (≥30 hari)"),
    ]
    out = []
    masks = [m.to_numpy() for m, _ in rules]
    labels = [lbl for _, lbl in rules]
    for i in range(len(df)):
        tags = [labels[j] for j in range(len(rules)) if masks[j][i]]
        out.append(", ".join(tags[:3]) if tags else "-")
    return pd.Series(out, index=df.index)


def main() -> None:
    os.makedirs(ART_DIR, exist_ok=True)
    df = load_data()
    X, y = df[FEATURES], df["lapse"]
    print(f"Data: {len(df):,} polis | lapse rate {y.mean():.3f}")

    # 1) Evaluasi holdout (model utama: regresi logistik) 75/25 + permutation importance
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    m = make_model().fit(X_tr, y_tr)
    p_te = m.predict_proba(X_te)[:, 1]
    auc_holdout = roc_auc_score(y_te, p_te)
    fpr, tpr, _ = roc_curve(y_te, p_te)
    idx = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
    roc = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}

    pi = permutation_importance(
        m, X_te, y_te, scoring="roc_auc", n_repeats=8, random_state=SEED, n_jobs=1
    )
    importance = sorted(
        [
            {
                "feature": f,
                "label": FEATURE_LABELS[f],
                "importance": float(pi.importances_mean[i]),
                "std": float(pi.importances_std[i]),
            }
            for i, f in enumerate(FEATURES)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    # 2) Cross-validation 5-fold: skor out-of-fold untuk setiap polis + efek kontak (cross-fitted)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(df))
    oof_alt = np.zeros(len(df))
    cf_true, cf_if_contacted = [], []
    fold_auc = []
    for tr, va in skf.split(X, y):
        mm = make_model().fit(X.iloc[tr], y.iloc[tr])
        oof[va] = mm.predict_proba(X.iloc[va])[:, 1]
        fold_auc.append(roc_auc_score(y.iloc[va], oof[va]))
        alt = make_challenger().fit(X.iloc[tr], y.iloc[tr])
        oof_alt[va] = alt.predict_proba(X.iloc[va])[:, 1]

        # Counterfactual (cross-fitted): polis yang belum dihubungi -> bagaimana jika dihubungi?
        Xv = X.iloc[va]
        Xv0 = Xv[Xv["contacted_before_renewal"] == 0]
        if len(Xv0):
            Xv1 = Xv0.copy()
            Xv1["contacted_before_renewal"] = 1
            cf_true.append(mm.predict_proba(Xv0)[:, 1])
            cf_if_contacted.append(mm.predict_proba(Xv1)[:, 1])

    auc_cv = roc_auc_score(y, oof)
    auc_alt = roc_auc_score(y, oof_alt)
    p0 = np.concatenate(cf_true).mean()
    p1 = np.concatenate(cf_if_contacted).mean()
    contact_effect = float(1 - p1 / p0)  # reduksi relatif probabilitas lapse bila dihubungi

    # 3) Model final pada seluruh data
    final = make_model().fit(X, y)
    joblib.dump(
        {"model": final, "features": FEATURES, "sklearn_version": sklearn.__version__},
        os.path.join(ART_DIR, "model.joblib"),
        compress=3,
    )

    # 4) Skor per polis
    out = df.drop(columns=["lapse"]).copy()
    out["contacted_before_renewal"] = out["contacted_before_renewal"].astype(bool)
    out["lapse_prob"] = oof.round(5)
    out["premium_at_risk"] = (out["lapse_prob"] * out["annual_premium"]).round(0)
    out["risk_flags"] = risk_flags(df)

    c_high = float(np.quantile(oof, 0.80))
    c_mid = float(np.quantile(oof, 0.50))
    out["risk_tier"] = np.where(
        out["lapse_prob"] >= c_high,
        "Tinggi",
        np.where(out["lapse_prob"] >= c_mid, "Sedang", "Rendah"),
    )
    out["agent_id"] = out["agent_id"].fillna("")
    out["renewal_date"] = out["renewal_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(os.path.join(ART_DIR, "scored_policies.csv"), index=False)

    # 5) Lift per desil (desil 10 = risiko tertinggi)
    tmp = pd.DataFrame({"p": oof, "y": y.values, "prem": df["annual_premium"].values})
    tmp["decile"] = pd.qcut(tmp["p"].rank(method="first"), 10, labels=False) + 1
    dec = (
        tmp.groupby("decile")
        .agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean"))
        .reset_index()
    )
    deciles = dec.round(4).to_dict(orient="records")

    metrics = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_policies": int(len(df)),
        "lapse_rate": float(y.mean()),
        "auc_holdout": float(auc_holdout),
        "auc_cv": float(auc_cv),
        "auc_cv_folds": [float(a) for a in fold_auc],
        "auc_alt_gbm": float(auc_alt),
        "roc": roc,
        "importance": importance,
        "deciles": deciles,
        "cutoff_high": c_high,
        "cutoff_mid": c_mid,
        "contact_effect": contact_effect,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
    }
    with open(os.path.join(ART_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"ROC-AUC holdout (25%) : {auc_holdout:.3f}")
    print(f"ROC-AUC CV 5-fold     : {auc_cv:.3f}  (pembanding gradient boosting {auc_alt:.3f})")
    print(f"Cutoff risiko tinggi (top 20%): {c_high:.3f} | sedang: {c_mid:.3f}")
    print(f"Estimasi reduksi relatif lapse bila dihubungi: {contact_effect:.1%}")
    print("Top fitur:", [(d['label'], round(d['importance'], 4)) for d in importance[:5]])


if __name__ == "__main__":
    main()
