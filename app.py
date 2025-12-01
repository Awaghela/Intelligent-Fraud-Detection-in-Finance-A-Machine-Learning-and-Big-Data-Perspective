import os
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# NEW: clustering & anomaly detection imports
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor

# Optional: SMOTE (if installed)
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None

# Optional: XGBoost (if installed)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

import plotly.express as px
import plotly.graph_objects as go


# -----------------------------------------------------------------------------
# PAGE CONFIG + GLOBAL STYLES
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud Detection Visual Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Soft background, card-like look, accent color etc.
st.markdown(
    """
    <style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #f4f7fb 0%, #ffffff 40%, #f9fbff 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #f5f5f9;
        border-right: 1px solid #e1e4eb;
    }

    /* Sidebar headers */
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        font-weight: 600;
        color: #20263c;
    }

    /* Slider label color */
    label[data-baseweb="typo-label"] {
        color: #333333;
        font-weight: 500;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        padding: 18px 16px;
        border-radius: 14px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
        border: 1px solid #e5e7f0;
    }
    div[data-testid="stMetric"] > label {
        font-size: 0.80rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
        font-weight: 600;
        color: #111827;
    }

    /* Tab labels */
    button[data-baseweb="tab"] {
        font-weight: 500;
        padding-top: 8px;
        padding-bottom: 8px;
    }

    /* Main content padding */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Fancy header
st.markdown(
    """
    <h1 style="margin:0, margin-bottom:0.4rem; font-size:1.8rem; font-weight:700; color:#111827;">
        Intelligent Fraud Detection Dashboard
    </h1>
    <p style="color:#4b5563; font-size:0.95rem; margin-top:0.4rem;">
        Explore fraud vs. legitimate trends, inspect model performance, compare raw vs. PCA datasets,
        and experiment with clustering & anomaly detection techniques.
    </p>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# DATA LOADING + CLEANING HELPERS
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_fraudtrain():
    """
    Load the raw fraudTrain dataset, clean it, and add engineered features.
    """
    if os.path.exists("fraud_clean.csv"):
        df_clean = pd.read_csv("fraud_clean.csv")
    else:
        df_raw = pd.read_csv("fraudTrain.csv")
        df_clean, _ = clean_fraud_dataframe(df_raw)

    df_feat = df_clean.copy()
    df_feat["trans_date_trans_time"] = pd.to_datetime(
        df_feat["trans_date_trans_time"], errors="coerce"
    )

    # Time features
    df_feat["hour"] = df_feat["trans_date_trans_time"].dt.hour
    df_feat["day_of_week"] = df_feat["trans_date_trans_time"].dt.dayofweek
    df_feat["is_weekend"] = df_feat["day_of_week"].isin([5, 6]).astype(int)

    # Distance feature (customer location vs merchant location)
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        )
        return 2 * R * np.arcsin(np.sqrt(a))

    df_feat["distance"] = haversine(
        df_feat["lat"],
        df_feat["long"],
        df_feat["merch_lat"],
        df_feat["merch_long"],
    )

    # Customer-level aggregates
    df_feat["avg_customer_amt"] = df_feat.groupby("cc_num")["amt"].transform("mean")
    df_feat["avg_customer_freq"] = df_feat.groupby("cc_num")["amt"].transform("count")

    return df_feat


@st.cache_data(show_spinner=False)
def load_creditcard():
    """
    Load the PCA / creditcard dataset and do minimal cleaning.
    """
    if os.path.exists("creditcard_clean.csv"):
        df = pd.read_csv("creditcard_clean.csv")
    else:
        df = pd.read_csv("creditcard.csv")
        if "Class" in df.columns:
            df = df.rename(columns={"Class": "is_fraud"})
        df = df.drop_duplicates()
        if "Amount" in df.columns:
            df = df[df["Amount"].ge(0)]
    return df


def to_datetime_safe(s, errors="coerce"):
    return pd.to_datetime(s, errors=errors)


def clip_coords(
    df, lat_col="lat", lon_col="long", merch_lat="merch_lat", merch_long="merch_long"
):
    mask_a = df[lat_col].between(-90, 90) & df[lon_col].between(-180, 180)
    mask_b = df[merch_lat].between(-90, 90) & df[merch_long].between(-180, 180)
    before = len(df)
    df = df[mask_a & mask_b].copy()
    return df, before - len(df)


def compute_age_years(dob_series, at_time_series):
    delta_days = (at_time_series - dob_series).dt.days
    return np.where(pd.notna(delta_days), delta_days / 365.25, np.nan)


def fill_categoricals(df, cat_cols, fill_value="Unknown"):
    for c in cat_cols:
        if df[c].dtype == "O":
            df[c] = df[c].fillna(fill_value)
    return df


def fill_numerics(df, num_cols, strategy="median"):
    if strategy == "median":
        fill_map = df[num_cols].median(numeric_only=True)
    elif strategy == "mean":
        fill_map = df[num_cols].mean(numeric_only=True)
    else:
        raise ValueError("strategy must be 'median' or 'mean'")
    df[num_cols] = df[num_cols].fillna(fill_map)
    return df


def drop_impossible_rows_fraud(df):
    before = len(df)
    df = df.dropna(subset=["is_fraud"])
    dropped_target_na = before - len(df)
    before = len(df)
    df = df[df["amt"].ge(0)]
    dropped_neg_amt = before - len(df)
    return df, {
        "dropped_target_na": dropped_target_na,
        "dropped_negative_amt": dropped_neg_amt,
    }


def clean_fraud_dataframe(df: pd.DataFrame):
    """
    Same cleaning logic as your Colab:
    - drop duplicates
    - parse dates
    - compute age and drop impossible ages
    - drop rows with missing target / negative amounts
    - filter invalid coordinates
    - fill missing values
    - drop PII-style columns
    """
    report = {}
    required = [
        "is_fraud",
        "amt",
        "trans_date_trans_time",
        "dob",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
    ]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    before = len(df)
    if "trans_num" in df.columns:
        df = df.drop_duplicates(subset=["trans_num"])
    else:
        df = df.drop_duplicates()
    report["dropped_duplicates"] = before - len(df)

    df["trans_date_trans_time"] = to_datetime_safe(df["trans_date_trans_time"])
    df["dob"] = to_datetime_safe(df["dob"])
    df["age_at_txn"] = compute_age_years(df["dob"], df["trans_date_trans_time"])

    before = len(df)
    df = df[
        (df["age_at_txn"].isna())
        | ((df["age_at_txn"] >= 10) & (df["age_at_txn"] <= 110))
    ].copy()
    report["dropped_age_out_of_range"] = before - len(df)

    df, drops = drop_impossible_rows_fraud(df)
    report.update(drops)

    df, dropped_coords = clip_coords(df, "lat", "long", "merch_lat", "merch_long")
    report["dropped_invalid_coords"] = dropped_coords

    if "zip" in df.columns:
        df["zip"] = df["zip"].astype(str).str.zfill(5)
    if "state" in df.columns:
        df["state"] = df["state"].astype(str).str.upper()

    feature_cols = [c for c in df.columns if c != "is_fraud"]
    cat_cols = [c for c in feature_cols if df[c].dtype == "O"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    df = fill_categoricals(df, cat_cols, fill_value="Unknown")
    df = fill_numerics(df, num_cols, strategy="median")

    feats_na = df[feature_cols].isna().sum().sum()
    targ_na = df["is_fraud"].isna().sum()
    report["remaining_feature_nans"] = int(feats_na)
    report["remaining_target_nans"] = int(targ_na)

    drop_cols = ["first", "last", "street", "city", "state", "zip"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    cols = [c for c in df.columns if c != "is_fraud"] + ["is_fraud"]
    df = df[cols]

    return df.reset_index(drop=True), report


# -----------------------------------------------------------------------------
# MODELING HELPERS (SUPERVISED)
# -----------------------------------------------------------------------------
def prepare_model_data_fraudtrain(df_feat):
    df_model = df_feat.copy()
    cat_cols = df_model.select_dtypes(include="object").columns
    encoder = LabelEncoder()
    for col in cat_cols:
        df_model[col] = encoder.fit_transform(df_model[col].astype(str))

    datetime_cols = df_model.select_dtypes(include="datetime").columns.tolist()
    df_model = df_model.drop(columns=datetime_cols, errors="ignore")

    X = df_model.drop("is_fraud", axis=1)
    y = df_model["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # SMOTE only for FraudTrain (raw) dataset
    if SMOTE is not None:
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    else:
        X_train_res, y_train_res = X_train, y_train

    return X_train_res, X_test, y_train_res, y_test, X.columns.tolist()


def prepare_model_data_creditcard(df_cc):
    df = df_cc.copy()
    feature_cols = [c for c in df.columns if c != "is_fraud"]
    X = df[feature_cols]
    y = df["is_fraud"].astype(int)

    if "Time" in X.columns:
        df_sorted = df.sort_values("Time")
        X = df_sorted[feature_cols]
        y = df_sorted["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols


def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, n_jobs=-1, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            objective="binary:logistic",
            eval_metric="auc",
            n_jobs=-1,
            random_state=42,
        )

    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        fitted[name] = mdl
    return fitted


def compute_metrics(model, X_test, y_test, threshold=0.5):
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc_roc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    cm = confusion_matrix(y_test, y_pred)
    precision_curve, recall_curve, thresholds = precision_recall_curve(y_test, proba)

    report = classification_report(
        y_test, y_pred, digits=3, output_dict=True
    )

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc_roc": auc_roc,
        "pr_auc": pr_auc,
        "cm": cm,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
        "thresholds": thresholds,
        "cls_report": report,
        "proba": proba,
        "y_pred": y_pred,
    }


# Cached pipelines – only run when first requested, then reused
@st.cache_resource(show_spinner=False)
def get_fraud_pipeline():
    df_fraud = load_fraudtrain()
    Xtr_fraud, Xte_fraud, ytr_fraud, yte_fraud, fraud_features = (
        prepare_model_data_fraudtrain(df_fraud)
    )
    models_fraud = train_models(Xtr_fraud, ytr_fraud)
    return df_fraud, models_fraud, Xte_fraud, yte_fraud, fraud_features


@st.cache_resource(show_spinner=False)
def get_cc_pipeline():
    df_cc = load_creditcard()
    Xtr_cc, Xte_cc, ytr_cc, yte_cc, cc_features = prepare_model_data_creditcard(df_cc)
    models_cc = train_models(Xtr_cc, ytr_cc)
    return df_cc, models_cc, Xte_cc, yte_cc, cc_features


# -----------------------------------------------------------------------------
# UNSUPERVISED / ANOMALY DETECTION HELPERS
# -----------------------------------------------------------------------------
def prepare_unsupervised_data(df):
    """
    Generic prep for clustering & anomaly detection:
    - label-encode categoricals
    - drop datetime
    - standardize all features
    """
    df_model = df.copy()

    # Drop datetime columns
    datetime_cols = df_model.select_dtypes(include="datetime").columns.tolist()
    df_model = df_model.drop(columns=datetime_cols, errors="ignore")

    # Encode categoricals
    cat_cols = df_model.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))

    feature_cols = [c for c in df_model.columns if c != "is_fraud"]
    X = df_model[feature_cols].values
    y = df_model["is_fraud"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols


def subsample_for_unsupervised(X, y, max_samples=20000, only_normal=False, random_state=42):
    """
    Helper to keep DBSCAN / SVM / Autoencoder from blowing up.
    """
    if only_normal:
        mask = (y == 0)
        X = X[mask]
        y = y[mask]

    n = X.shape[0]
    if n <= max_samples:
        return X, y

    rng = np.random.RandomState(random_state)
    idx = rng.choice(n, size=max_samples, replace=False)
    return X[idx], y[idx]


def compute_anomaly_metrics(y_true, scores, y_pred, pos_label=1):
    """
    y_true: 0/1 (1 = fraud/anomaly)
    scores: higher = more anomalous
    y_pred: 0/1 predicted anomaly flag
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    try:
        auc_roc = roc_auc_score(y_true, scores)
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)
    except ValueError:
        # e.g., scores are constant
        auc_roc = float("nan")
        pr_auc = float("nan")
        precision_curve = np.array([0.0, 1.0])
        recall_curve = np.array([0.0, 1.0])

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc_roc": auc_roc,
        "pr_auc": pr_auc,
        "cm": cm,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
    }


# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS (UI-ENHANCED)
# -----------------------------------------------------------------------------
st.sidebar.markdown("### Controls")

dataset_choice = st.sidebar.radio(
    "Active dataset",
    ["FraudTrain (Raw)", "CreditCard (PCA)"],
    index=0,
    help="All charts and models below will use this dataset.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model sensitivity (supervised)")

model_threshold = st.sidebar.slider(
    "Fraud probability threshold",
    min_value=0.01,
    max_value=0.99,
    value=0.5,
    step=0.01,
    help=(
        "Lower threshold = more sensitive (higher recall, more false positives). "
        "Higher threshold = more conservative (higher precision, more missed fraud)."
    ),
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Performance / Sampling")

max_rows = st.sidebar.number_input(
    "Max rows to sample for plots",
    min_value=1000,
    max_value=200_000,
    value=50_000,
    step=1000,
    help="Sampling is only for visuals. Models still train on the full dataset.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Tip: start with the FraudTrain dataset, then use the comparison & anomaly tabs "
    "to see how feature representations and algorithms behave."
)


# -----------------------------------------------------------------------------
# LOAD + TRAIN ONLY THE SELECTED DATASET
# -----------------------------------------------------------------------------
if dataset_choice == "FraudTrain (Raw)":
    with st.spinner("Loading & training on FraudTrain (Raw)..."):
        df_active, models_active, Xte_active, yte_active, feature_names_active = (
            get_fraud_pipeline()
        )
elif dataset_choice == "CreditCard (PCA)":
    with st.spinner("Loading & training on CreditCard (PCA)..."):
        df_active, models_active, Xte_active, yte_active, feature_names_active = (
            get_cc_pipeline()
        )
else:
    st.stop()

# Sample subset for plots
df_sample = df_active.sample(
    min(max_rows, len(df_active)), random_state=42
)

# Top metrics
total_tx = len(df_active)
n_fraud = int(df_active["is_fraud"].sum())
fraud_rate = n_fraud / total_tx if total_tx > 0 else 0

# Prefer XGBoost as main model if available, else Gradient Boosting, else first model
if "XGBoost" in models_active:
    main_model_name = "XGBoost"
elif "Gradient Boosting" in models_active:
    main_model_name = "Gradient Boosting"
else:
    main_model_name = list(models_active.keys())[0]

metrics_main_active = compute_metrics(
    models_active[main_model_name], Xte_active, yte_active, model_threshold
)

st.markdown("#### Snapshot of current run")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Active Dataset", dataset_choice)
c2.metric("Total Transactions", f"{total_tx:,}")
c3.metric("Fraud Cases", f"{n_fraud:,}")
c4.metric("Fraud Rate", f"{fraud_rate * 100:.3f}%")
c5.metric(f"ROC AUC ({main_model_name})", f"{metrics_main_active['auc_roc']:.3f}")


# -----------------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------------
tab_overview, tab_trends, tab_perf, tab_feat, tab_heat, tab_insights, tab_unsup, tab_compare = st.tabs(
    [
        "Overview",
        "Fraud Trends",
        "Model Performance",
        "Feature Importance",
        "Heatmaps",
        "Risk Insights",
        "Clustering & Anomaly Detection",
        "Dataset Comparison",
    ]
)

# ---------- OVERVIEW ----------
with tab_overview:
    st.subheader("Dataset Snapshot")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            High-level overview of the selected dataset: class imbalance and a small sample of rows.
            This is where we sanity-check the data before trusting any model results.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.write("### Class Distribution")
    fig_pie = px.pie(
        df_active,
        names="is_fraud",
        title="Fraud vs Legitimate Transactions",
        hole=0.4,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(template="plotly_white")
    st.plotly_chart(fig_pie, width="stretch")

    st.write("### Sample Rows")
    st.dataframe(df_sample.head(20))


# ---------- FRAUD TRENDS ----------
with tab_trends:
    st.subheader("Fraud vs Legitimate Trends Over Time")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            Inspect how transaction volume and fraud rate evolve over time or time bins.
            Spikes or structural changes here can indicate attacks or policy changes.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if dataset_choice == "FraudTrain (Raw)":
        df_time = df_active.copy()
        df_time["trans_date_trans_time"] = pd.to_datetime(
            df_time["trans_date_trans_time"], errors="coerce"
        )
        df_time["date"] = df_time["trans_date_trans_time"].dt.date

        trend = (
            df_time.groupby("date")["is_fraud"]
            .agg(["count", "sum"])
            .rename(columns={"count": "total_tx", "sum": "fraud_tx"})
            .reset_index()
        )
        trend["fraud_rate"] = trend["fraud_tx"] / trend["total_tx"]

        fig1 = px.line(
            trend,
            x="date",
            y=["total_tx", "fraud_tx"],
            labels={"value": "Transaction Count", "variable": "Type"},
            title="Daily Transactions vs Fraud",
        )
        fig1.update_layout(template="plotly_white")
        st.plotly_chart(fig1, width="stretch")

        fig2 = px.line(
            trend,
            x="date",
            y="fraud_rate",
            labels={"fraud_rate": "Fraud Rate"},
            title="Daily Fraud Rate",
        )
        fig2.update_layout(template="plotly_white")
        st.plotly_chart(fig2, width="stretch")

    else:
        df_time = df_active.copy()
        if "Time" in df_time.columns:
            df_time["time_bin"] = (df_time["Time"] // (60 * 60)).astype(int)
            trend = (
                df_time.groupby("time_bin")["is_fraud"]
                .agg(["count", "sum"])
                .rename(columns={"count": "total_tx", "sum": "fraud_tx"})
                .reset_index()
            )
            trend["fraud_rate"] = trend["fraud_tx"] / trend["total_tx"]

            fig1 = px.line(
                trend,
                x="time_bin",
                y=["total_tx", "fraud_tx"],
                labels={
                    "value": "Transaction Count",
                    "variable": "Type",
                    "time_bin": "Time Bin (hours)",
                },
                title="Transactions vs Fraud by Time Bin",
            )
            fig1.update_layout(template="plotly_white")
            st.plotly_chart(fig1, width="stretch")

            fig2 = px.line(
                trend,
                x="time_bin",
                y="fraud_rate",
                labels={
                    "fraud_rate": "Fraud Rate",
                    "time_bin": "Time Bin (hours)",
                },
                title="Fraud Rate by Time Bin",
            )
            fig2.update_layout(template="plotly_white")
            st.plotly_chart(fig2, width="stretch")
        else:
            st.warning("Time feature not found in PCA dataset.")


# ---------- MODEL PERFORMANCE ----------
with tab_perf:
    st.subheader("Model Performance & Metrics (Supervised)")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            Compare different supervised models at the current probability threshold. 
            Use the confusion matrix and precision–recall curve to understand trade-offs between catching fraud and avoiding false alarms.
        </p>
        """,
        unsafe_allow_html=True,
    )

    model_options = list(models_active.keys())

    # Prefer XGBoost as default selection if available, else Gradient Boosting, else first
    if "XGBoost" in model_options:
        default_idx = model_options.index("XGBoost")
    elif "Gradient Boosting" in model_options:
        default_idx = model_options.index("Gradient Boosting")
    else:
        default_idx = 0

    model_choice = st.selectbox("Select model", model_options, index=default_idx)

    model = models_active[model_choice]
    metrics = compute_metrics(model, Xte_active, yte_active, model_threshold)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    c2.metric("Precision", f"{metrics['precision']:.3f}")
    c3.metric("Recall", f"{metrics['recall']:.3f}")
    c4.metric("F1-Score", f"{metrics['f1']:.3f}")
    c5.metric("ROC AUC", f"{metrics['auc_roc']:.3f}")

    st.write("### Confusion Matrix")
    cm = metrics["cm"]
    cm_fig = px.imshow(
        cm,
        x=["Pred 0 (Legit)", "Pred 1 (Fraud)"],
        y=["True 0 (Legit)", "True 1 (Fraud)"],
        text_auto=True,
        color_continuous_scale="Blues",
    )
    cm_fig.update_layout(
        coloraxis_showscale=False,
        template="plotly_white",
        margin=dict(l=40, r=20, t=40, b=40),
        font=dict(size=11),
    )
    st.plotly_chart(cm_fig, width="stretch")

    st.write("### Precision-Recall Curve")
    pr_fig = go.Figure()
    pr_fig.add_trace(
        go.Scatter(
            x=metrics["recall_curve"],
            y=metrics["precision_curve"],
            mode="lines",
            name="PR Curve",
        )
    )
    pr_fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        title=f"Precision-Recall (PR AUC = {metrics['pr_auc']:.3f})",
        template="plotly_white",
    )
    st.plotly_chart(pr_fig, width="stretch")

    st.write("### Detailed Classification Report")
    st.json(metrics["cls_report"])


# ---------- FEATURE IMPORTANCE ----------
with tab_feat:
    st.subheader("Feature Importance")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            See which features the Random Forest model relies on most when distinguishing fraud from legitimate transactions.
            This helps with model explainability and with designing rule-based controls.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if (
        "Random Forest" in models_active
        and hasattr(models_active["Random Forest"], "feature_importances_")
    ):
        model_for_importance = models_active["Random Forest"]
        importances = model_for_importance.feature_importances_
        imp_df = (
            pd.DataFrame(
                {"feature": feature_names_active, "importance": importances}
            )
            .sort_values("importance", ascending=False)
            .head(20)
        )

        fig_imp = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Top Feature Importances (Random Forest)",
        )
        fig_imp.update_layout(
            yaxis={"categoryorder": "total ascending"},
            template="plotly_white",
        )
        st.plotly_chart(fig_imp, width="stretch")
    else:
        st.warning(
            "Random Forest not available or does not expose feature_importances_."
        )


# ---------- HEATMAPS ----------
with tab_heat:
    st.subheader("Geographic / Time-Based Heatmaps")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            Explore when and where fraud tends to cluster. 
            Spatial and temporal patterns can inform additional controls or monitoring rules.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if dataset_choice == "FraudTrain (Raw)":
        st.write("### Merchant Location – Fraud Rate Density (Lat/Long)")

        df_geo = df_sample.copy()
        df_geo["fraud_flag"] = df_geo["is_fraud"].astype(int)

        fig_geo = px.density_heatmap(
            df_geo,
            x="long",
            y="lat",
            z="fraud_flag",
            nbinsx=60,
            nbinsy=60,
            color_continuous_scale="Reds",
            title="Fraud Density by Merchant Location (Longitude vs Latitude)",
        )
        fig_geo.update_xaxes(title="Longitude")
        fig_geo.update_yaxes(title="Latitude")
        fig_geo.update_layout(template="plotly_white")
        st.plotly_chart(fig_geo, width="stretch")

        st.write("### Hour-of-Day vs Day-of-Week Fraud Heatmap")
        pivot = (
            df_sample.groupby(["day_of_week", "hour"])["is_fraud"]
            .mean()
            .reset_index()
        )
        pivot["fraud_rate"] = pivot["is_fraud"]
        heat = pivot.pivot(
            index="day_of_week", columns="hour", values="fraud_rate"
        )

        fig_heat = px.imshow(
            heat,
            aspect="auto",
            color_continuous_scale="Reds",
            labels={
                "x": "Hour of Day",
                "y": "Day of Week",
                "color": "Fraud Rate",
            },
            title="Fraud Rate Heatmap (Day-of-Week × Hour)",
        )
        fig_heat.update_layout(template="plotly_white")
        st.plotly_chart(fig_heat, width="stretch")

    else:
        st.write("### PCA Feature Space – Fraud Distribution")
        df_cc_sample = df_sample.copy()
        pca_cols = [c for c in df_cc_sample.columns if c.startswith("V")]
        if len(pca_cols) >= 2:
            fig_pca = px.scatter(
                df_cc_sample,
                x=pca_cols[0],
                y=pca_cols[1],
                color="is_fraud",
                opacity=0.6,
                title=f"Fraud Distribution in PCA Space ({pca_cols[0]} vs {pca_cols[1]})",
            )
            fig_pca.update_layout(template="plotly_white")
            st.plotly_chart(fig_pca, width="stretch")
        else:
            st.warning("PCA feature columns (V1–V28) not found.")

        if "Time" in df_cc_sample.columns:
            st.write("### Time vs Amount Fraud Heatmap")
            df_heat = df_cc_sample.copy()
            df_heat["time_bin"] = (df_heat["Time"] // (60 * 60)).astype(int)

            # qcut -> Interval; convert to string for Plotly
            df_heat["amount_bin"] = pd.qcut(
                df_heat["Amount"], q=20, duplicates="drop"
            )
            df_heat["amount_bin"] = df_heat["amount_bin"].astype(str)

            pivot = (
                df_heat.groupby(["time_bin", "amount_bin"])["is_fraud"]
                .mean()
                .reset_index()
            )
            pivot["fraud_rate"] = pivot["is_fraud"]
            heat = pivot.pivot(
                index="amount_bin", columns="time_bin", values="fraud_rate"
            )

            fig_heat = px.imshow(
                heat,
                aspect="auto",
                color_continuous_scale="Reds",
                labels={
                    "x": "Time Bin (hours)",
                    "y": "Amount Bin",
                    "color": "Fraud Rate",
                },
                title="Fraud Rate Heatmap (Time × Amount)",
            )
            fig_heat.update_layout(template="plotly_white")
            st.plotly_chart(fig_heat, width="stretch")


# ---------- RISK INSIGHTS (TRANSACTION / DEMOGRAPHICS / MERCHANTS) ----------
with tab_insights:
    st.subheader("Risk Insights – Transaction, Demographic & Merchant Patterns")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            This tab connects directly to the planned observations: transaction patterns, customer demographics,
            and merchant/distance-based risk. Most of these are specific to the FraudTrain (raw) dataset.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if dataset_choice != "FraudTrain (Raw)":
        st.info(
            "Risk insights are based on the richer FraudTrain dataset "
            "(categories, demographics, merchant info). "
            "Switch to 'FraudTrain (Raw)' in the sidebar to see these plots."
        )
    else:
        # --- Transaction Patterns ---
        st.markdown("### Transaction Patterns")

        cols_tp = st.columns(2)

        # Fraud risk by category
        with cols_tp[0]:
            if "category" in df_active.columns:
                df_cat = (
                    df_active.groupby("category")["is_fraud"]
                    .agg(["count", "mean"])
                    .rename(columns={"count": "txn_count", "mean": "fraud_rate"})
                    .reset_index()
                )
                df_cat = df_cat.sort_values("fraud_rate", ascending=False)

                fig_cat = px.bar(
                    df_cat,
                    x="fraud_rate",
                    y="category",
                    orientation="h",
                    hover_data=["txn_count"],
                    labels={"fraud_rate": "Fraud Rate"},
                    title="Fraud Rate by Transaction Category",
                )
                fig_cat.update_layout(
                    template="plotly_white",
                    yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig_cat, width="stretch")
            else:
                st.warning("Category column not found in FraudTrain dataset.")

        # Fraud risk by amount bucket (small vs large)
        with cols_tp[1]:
            if "amt" in df_active.columns:
                df_amt = df_active.copy()
                df_amt = df_amt[df_amt["amt"].notna()]
                # Amount buckets: small / medium / large / very large
                df_amt["amount_bucket"] = pd.qcut(
                    df_amt["amt"],
                    q=[0, 0.25, 0.75, 0.95, 1.0],
                    labels=["Small (Q1)", "Medium (Q2–Q3)", "Large (Q3–Q4)", "Very Large (Top 5%)"],
                    duplicates="drop",
                )
                df_amt["amount_bucket"] = df_amt["amount_bucket"].astype(str)

                df_amt_group = (
                    df_amt.groupby("amount_bucket")["is_fraud"]
                    .mean()
                    .reset_index(name="fraud_rate")
                )

                fig_amt = px.bar(
                    df_amt_group,
                    x="amount_bucket",
                    y="fraud_rate",
                    labels={"fraud_rate": "Fraud Rate", "amount_bucket": "Amount Bucket"},
                    title="Fraud Rate by Transaction Amount Bucket",
                )
                fig_amt.update_layout(template="plotly_white")
                st.plotly_chart(fig_amt, width="stretch")
            else:
                st.warning("Amount column not found in FraudTrain dataset.")

        st.caption(
            "Use these two charts to discuss: higher risk in certain categories, "
            "and whether small 'test' amounts or very large amounts have elevated fraud rates."
        )

        # --- Customer Demographics ---
        st.markdown("### Customer Demographics")

        cols_demo = st.columns(3)

        # Age groups
        with cols_demo[0]:
            if "age_at_txn" in df_active.columns:
                df_age = df_active.copy()
                df_age = df_age[df_age["age_at_txn"].notna()]
                df_age["age_group"] = pd.cut(
                    df_age["age_at_txn"],
                    bins=[0, 25, 35, 45, 55, 65, 120],
                    labels=["<25", "25–35", "35–45", "45–55", "55–65", "65+"],
                    include_lowest=True,
                )
                df_age["age_group"] = df_age["age_group"].astype(str)

                df_age_group = (
                    df_age.groupby("age_group")["is_fraud"]
                    .mean()
                    .reset_index(name="fraud_rate")
                )

                fig_age = px.bar(
                    df_age_group,
                    x="age_group",
                    y="fraud_rate",
                    labels = {"age_group": "Age Group", "fraud_rate": "Fraud Rate"},
                    title="Fraud Rate by Age Group",
                )
                fig_age.update_layout(template="plotly_white")
                st.plotly_chart(fig_age, width="stretch")
            else:
                st.warning("Age feature not available (age_at_txn).")

        # Gender
        with cols_demo[1]:
            if "gender" in df_active.columns:
                df_gender = (
                    df_active.groupby("gender")["is_fraud"]
                    .agg(["count", "mean"])
                    .rename(columns={"count": "txn_count", "mean": "fraud_rate"})
                    .reset_index()
                )

                fig_gender = px.bar(
                    df_gender,
                    x="gender",
                    y="fraud_rate",
                    hover_data=["txn_count"],
                    labels={"fraud_rate": "Fraud Rate", "gender": "Gender"},
                    title="Fraud Rate by Gender",
                )
                fig_gender.update_layout(template="plotly_white")
                st.plotly_chart(fig_gender, width="stretch")
            else:
                st.warning("Gender column not found.")

        # Top professions by fraud rate
        with cols_demo[2]:
            if "job" in df_active.columns:
                df_job = (
                    df_active.groupby("job")["is_fraud"]
                    .agg(["count", "mean"])
                    .rename(columns={"count": "txn_count", "mean": "fraud_rate"})
                    .reset_index()
                )
                # Only show jobs with enough volume
                df_job = df_job[df_job["txn_count"] >= 100]
                df_job = df_job.sort_values("fraud_rate", ascending=False).head(10)

                fig_job = px.bar(
                    df_job,
                    x="fraud_rate",
                    y="job",
                    orientation="h",
                    hover_data=["txn_count"],
                    labels={"fraud_rate": "Fraud Rate", "job": "Profession"},
                    title="Top Professions by Fraud Rate (min 100 txns)",
                )
                fig_job.update_layout(
                    template="plotly_white",
                    yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig_job, width="stretch")
            else:
                st.warning("Job/profession column not found.")

        st.caption(
            "These plots support the demographic bullet points: certain age bands, genders, "
            "or professions may exhibit different fraud risk."
        )

        # --- Merchant & Distance Insights (NO STATE PLOT) ---
        st.markdown("### Merchant & Distance Insights")

        cols_geo = st.columns(2)

        # Top risky merchants
        with cols_geo[0]:
            merchant_col = None
            for cand in ["merchant", "merch_name", "merchant_name"]:
                if cand in df_active.columns:
                    merchant_col = cand
                    break

            if merchant_col is not None:
                df_merch = (
                    df_active.groupby(merchant_col)["is_fraud"]
                    .agg(["count", "mean"])
                    .rename(columns={"count": "txn_count", "mean": "fraud_rate"})
                    .reset_index()
                )
                df_merch = df_merch[df_merch["txn_count"] >= 50]
                df_merch = df_merch.sort_values("fraud_rate", ascending=False).head(10)

                fig_merch = px.bar(
                    df_merch,
                    x="fraud_rate",
                    y=merchant_col,
                    orientation="h",
                    hover_data=["txn_count"],
                    labels={"fraud_rate": "Fraud Rate", merchant_col: "Merchant"},
                    title="Top Merchants by Fraud Rate (min 50 txns)",
                )
                fig_merch.update_layout(
                    template="plotly_white",
                    yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig_merch, width="stretch")
            else:
                st.warning("Merchant column not found.")

        # Fraud vs distance from customer location
        with cols_geo[1]:
            if "distance" in df_active.columns:
                df_dist = df_active.copy()
                df_dist = df_dist[df_dist["distance"].notna()]
                df_dist["distance_bucket"] = pd.cut(
                    df_dist["distance"],
                    bins=[0, 5, 20, 50, 100, 500, 5000, np.inf],
                    labels=[
                        "0–5 km",
                        "5–20 km",
                        "20–50 km",
                        "50–100 km",
                        "100–500 km",
                        "500–5000 km",
                        "5000+ km",
                    ],
                    include_lowest=True,
                )
                df_dist["distance_bucket"] = df_dist["distance_bucket"].astype(str)

                df_dist_group = (
                    df_dist.groupby("distance_bucket")["is_fraud"]
                    .mean()
                    .reset_index(name="fraud_rate")
                )

                fig_dist = px.bar(
                    df_dist_group,
                    x="distance_bucket",
                    y="fraud_rate",
                    labels={
                        "distance_bucket": "Customer–Merchant Distance",
                        "fraud_rate": "Fraud Rate",
                    },
                    title="Fraud Rate vs Distance from Customer Location",
                )
                fig_dist.update_layout(template="plotly_white")
                st.plotly_chart(fig_dist, width="stretch")
            else:
                st.warning("Distance feature not found.")

        st.caption(
            "Use these to support statements about merchants with high fraud percentages, "
            "and about higher risk for transactions far from the customer's usual location."
        )


# ---------- CLUSTERING & ANOMALY DETECTION ----------
with tab_unsup:
    st.subheader("Clustering & Anomaly Detection")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.6rem;">
            This tab implements unsupervised and semi-supervised techniques:
            <b>K-Means</b>, <b>DBSCAN</b>, <b>Isolation Forest</b>, <b>One-Class SVM</b>, and an <b>Autoencoder-style</b> model.
            These focus on unusual patterns and emerging fraud that may not be well represented in labeled training data.
        </p>
        """,
        unsafe_allow_html=True,
    )

    algo_choice = st.selectbox(
        "Select algorithm",
        [
            "K-Means (distance-based clustering)",
            "DBSCAN (density-based clustering)",
            "Isolation Forest",
            "One-Class SVM",
            "Autoencoder (MLP reconstruction)",
        ],
    )

    anomaly_fraction = st.slider(
        "Assumed fraud / anomaly rate in test data (for thresholding)",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
    )

    max_unsup_samples = st.number_input(
        "Max training samples for unsupervised models",
        min_value=2000,
        max_value=50000,
        value=20000,
        step=1000,
        help="Used to subsample training data for DBSCAN, One-Class SVM, and Autoencoder.",
    )

    with st.spinner("Preparing data for unsupervised algorithms..."):
        X_train_u, X_test_u, y_train_u, y_test_u, unsup_features = prepare_unsupervised_data(
            df_active
        )

    # y_true = fraud label (1 = fraud)
    y_true = y_test_u

    # Train & score based on selected algorithm
    if algo_choice == "K-Means (distance-based clustering)":
        k_clusters = st.slider("Number of clusters (K)", 2, 8, 3, 1)
        with st.spinner("Running K-Means clustering..."):
            X_train_small, _ = subsample_for_unsupervised(
                X_train_u, y_train_u, max_samples=max_unsup_samples, only_normal=False
            )
            kmeans = KMeans(
                n_clusters=k_clusters,
                random_state=42,
                n_init=10,
            )
            kmeans.fit(X_train_small)
            # Distance to nearest centroid as anomaly score
            dists = kmeans.transform(X_test_u)
            scores = dists.min(axis=1)
            # Higher distance = more anomalous
            thr = np.quantile(scores, 1 - anomaly_fraction)
            y_pred = (scores >= thr).astype(int)

    elif algo_choice == "DBSCAN (density-based clustering)":
        eps_val = st.slider("DBSCAN eps (radius)", 0.1, 3.0, 0.8, 0.1)
        min_samples_val = st.slider("DBSCAN min_samples", 5, 100, 20, 5)
        with st.spinner("Running DBSCAN clustering..."):
            X_train_small, _ = subsample_for_unsupervised(
                X_train_u, y_train_u, max_samples=max_unsup_samples, only_normal=False
            )
            X_all = np.vstack([X_train_small, X_test_u])
            dbs = DBSCAN(eps=eps_val, min_samples=min_samples_val)
            labels_all = dbs.fit_predict(X_all)
            labels_test = labels_all[len(X_train_small):]
            # DBSCAN: label -1 = noise/outlier (treat as anomaly)
            y_pred = (labels_test == -1).astype(int)
            # Use binary predictions as scores for PR/ROC
            scores = y_pred.astype(float)
            thr = None  # already binary

    elif algo_choice == "Isolation Forest":
        with st.spinner("Running Isolation Forest..."):
            X_train_norm, y_train_norm = subsample_for_unsupervised(
                X_train_u, y_train_u, max_samples=max_unsup_samples, only_normal=True
            )
            iso = IsolationForest(
                n_estimators=200,
                contamination=anomaly_fraction,
                random_state=42,
                n_jobs=-1,
            )
            iso.fit(X_train_norm)
            # score_samples: lower scores = more anomalous, so negate
            scores = -iso.score_samples(X_test_u)
            thr = np.quantile(scores, 1 - anomaly_fraction)
            y_pred = (scores >= thr).astype(int)

    elif algo_choice == "One-Class SVM":
        with st.spinner("Running One-Class SVM..."):
            X_train_norm, y_train_norm = subsample_for_unsupervised(
                X_train_u, y_train_u, max_samples=min(10000, max_unsup_samples), only_normal=True
            )
            oc = OneClassSVM(kernel="rbf", gamma="scale", nu=anomaly_fraction)
            oc.fit(X_train_norm)
            # decision_function: higher = more normal -> we invert
            scores = -oc.decision_function(X_test_u)
            thr = np.quantile(scores, 1 - anomaly_fraction)
            y_pred = (scores >= thr).astype(int)

    else:  # Autoencoder (MLP reconstruction)
        with st.spinner("Training Autoencoder-style MLP..."):
            X_train_norm, y_train_norm = subsample_for_unsupervised(
                X_train_u, y_train_u, max_samples=min(15000, max_unsup_samples), only_normal=True
            )
            # Simple symmetric MLP as reconstruction model
            ae = MLPRegressor(
                hidden_layer_sizes=(32, 16, 32),
                activation="relu",
                solver="adam",
                max_iter=50,
                random_state=42,
                verbose=False,
            )
            ae.fit(X_train_norm, X_train_norm)
            recon = ae.predict(X_test_u)
            errors = np.mean((X_test_u - recon) ** 2, axis=1)
            scores = errors  # higher reconstruction error = more anomalous
            thr = np.quantile(scores, 1 - anomaly_fraction)
            y_pred = (scores >= thr).astype(int)

    # Compute anomaly-detection metrics
    metrics_unsup = compute_anomaly_metrics(y_true, scores, y_pred)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics_unsup['accuracy']:.3f}")
    c2.metric("Precision (fraud=1)", f"{metrics_unsup['precision']:.3f}")
    c3.metric("Recall (fraud=1)", f"{metrics_unsup['recall']:.3f}")
    c4.metric("F1-Score", f"{metrics_unsup['f1']:.3f}")
    c5.metric("ROC AUC", f"{metrics_unsup['auc_roc']:.3f}" if not np.isnan(metrics_unsup["auc_roc"]) else "N/A")

    st.write("### Confusion Matrix (Anomaly vs Fraud Label)")
    cm_unsup = metrics_unsup["cm"]
    cm_fig_unsup = px.imshow(
        cm_unsup,
        x=["Pred 0 (Normal)", "Pred 1 (Anomaly)"],
        y=["True 0 (Legit)", "True 1 (Fraud)"],
        text_auto=True,
        color_continuous_scale="Blues",
    )
    cm_fig_unsup.update_layout(
        coloraxis_showscale=False,
        template="plotly_white",
        margin=dict(l=40, r=20, t=40, b=40),
        font=dict(size=11),
    )
    st.plotly_chart(cm_fig_unsup, width="stretch")

    st.write("### Anomaly Score Distribution")
    fig_hist = px.histogram(
        x=scores,
        nbins=50,
        labels={"x": "Anomaly Score"},
        title="Distribution of Anomaly Scores on Test Set",
    )
    if algo_choice != "DBSCAN (density-based clustering)" and thr is not None:
        fig_hist.add_vline(
            x=thr,
            line_dash="dash",
            annotation_text="Threshold",
            annotation_position="top right",
        )
    fig_hist.update_layout(template="plotly_white")
    st.plotly_chart(fig_hist, width="stretch")

    if not np.isnan(metrics_unsup["pr_auc"]):
        st.write("### Precision–Recall Curve (using anomaly scores)")
        pr_fig_unsup = go.Figure()
        pr_fig_unsup.add_trace(
            go.Scatter(
                x=metrics_unsup["recall_curve"],
                y=metrics_unsup["precision_curve"],
                mode="lines",
                name="PR Curve",
            )
        )
        pr_fig_unsup.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            title=f"Anomaly Precision–Recall (PR AUC = {metrics_unsup['pr_auc']:.3f})",
            template="plotly_white",
        )
        st.plotly_chart(pr_fig_unsup, width="stretch")
    else:
        st.info(
            "PR AUC not available (scores constant or DBSCAN binary labels only). "
            "You can still interpret the confusion matrix and basic metrics."
        )

    st.caption(
        "Use this tab to explain how each unsupervised / anomaly detection method works:\n"
        "- K-Means & DBSCAN: cluster normal behaviour and highlight strange points.\n"
        "- Isolation Forest & One-Class SVM: learn the boundary of 'normal' transactions.\n"
        "- Autoencoder: learns to reconstruct normal patterns; high reconstruction error = suspicious."
    )


# ---------- DATASET COMPARISON ----------
with tab_compare:
    st.subheader("Normal vs PCA Dataset – Model Comparison")
    st.markdown(
        """
        <p style="color:#6b7280; font-size:0.9rem; margin-bottom:0.4rem;">
            Side-by-side metrics for the raw engineered dataset and the PCA dataset,
            using the same model families. This highlights how feature representation impacts performance.
        </p>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner(
        "Loading & training both datasets for comparison (cached after first run)..."
    ):
        df_fraud, models_fraud, Xte_fraud, yte_fraud, fraud_features = (
            get_fraud_pipeline()
        )
        df_cc, models_cc, Xte_cc, yte_cc, cc_features = get_cc_pipeline()

        # Prefer XGBoost as main comparison model if available
        if "XGBoost" in models_fraud:
            fraud_main_name = "XGBoost"
        elif "Gradient Boosting" in models_fraud:
            fraud_main_name = "Gradient Boosting"
        else:
            fraud_main_name = list(models_fraud.keys())[0]

        if "XGBoost" in models_cc:
            cc_main_name = "XGBoost"
        elif "Gradient Boosting" in models_cc:
            cc_main_name = "Gradient Boosting"
        else:
            cc_main_name = list(models_cc.keys())[0]

        fraud_metrics = compute_metrics(
            models_fraud[fraud_main_name],
            Xte_fraud,
            yte_fraud,
            model_threshold,
        )
        cc_metrics = compute_metrics(
            models_cc[cc_main_name], Xte_cc, yte_cc, model_threshold
        )

    # --- Main model summary (one row per dataset) ---
    summary_rows = [
        {
            "Dataset": "FraudTrain (Raw)",
            "Main Model": fraud_main_name,
            "Accuracy": fraud_metrics["accuracy"],
            "Precision": fraud_metrics["precision"],
            "Recall": fraud_metrics["recall"],
            "F1-Score": fraud_metrics["f1"],
            "ROC AUC": fraud_metrics["auc_roc"],
            "PR AUC": fraud_metrics["pr_auc"],
            "Total Tx": len(df_fraud),
            "Fraud Cases": int(df_fraud["is_fraud"].sum()),
        },
        {
            "Dataset": "CreditCard (PCA)",
            "Main Model": cc_main_name,
            "Accuracy": cc_metrics["accuracy"],
            "Precision": cc_metrics["precision"],
            "Recall": cc_metrics["recall"],
            "F1-Score": cc_metrics["f1"],
            "ROC AUC": cc_metrics["auc_roc"],
            "PR AUC": cc_metrics["pr_auc"],
            "Total Tx": len(df_cc),
            "Fraud Cases": int(df_cc["is_fraud"].sum()),
        },
    ]

    summary_df = pd.DataFrame(summary_rows)
    st.write("### Summary Metrics")
    st.dataframe(
        summary_df.style.format(
            {
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-Score": "{:.3f}",
                "ROC AUC": "{:.3f}",
                "PR AUC": "{:.3f}",
            }
        )
    )

    # --- Per-model comparison across datasets ---
    st.markdown("### Per-Model Comparison Across Datasets")

    # Only compare models that exist in BOTH pipelines
    common_models = sorted(set(models_fraud.keys()) & set(models_cc.keys()))
    metric_rows = []

    for m in common_models:
        fm = compute_metrics(models_fraud[m], Xte_fraud, yte_fraud, model_threshold)
        cm_ = compute_metrics(models_cc[m], Xte_cc, yte_cc, model_threshold)

        metric_rows.append(
            {
                "Dataset": "FraudTrain (Raw)",
                "Model": m,
                "Accuracy": fm["accuracy"],
                "Precision": fm["precision"],
                "Recall": fm["recall"],
                "F1-Score": fm["f1"],
                "ROC AUC": fm["auc_roc"],
                "PR AUC": fm["pr_auc"],
            }
        )
        metric_rows.append(
            {
                "Dataset": "CreditCard (PCA)",
                "Model": m,
                "Accuracy": cm_["accuracy"],
                "Precision": cm_["precision"],
                "Recall": cm_["recall"],
                "F1-Score": cm_["f1"],
                "ROC AUC": cm_["auc_roc"],
                "PR AUC": cm_["pr_auc"],
            }
        )

    metrics_compare_df = pd.DataFrame(metric_rows)

    st.dataframe(
        metrics_compare_df.style.format(
            {
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-Score": "{:.3f}",
                "ROC AUC": "{:.3f}",
                "PR AUC": "{:.3f}",
            }
        )
    )

    # --- Graphs: ROC AUC and Recall by model & dataset ---
    col_roc, col_recall = st.columns(2)

    with col_roc:
        fig_roc = px.bar(
            metrics_compare_df,
            x="Model",
            y="ROC AUC",
            color="Dataset",
            barmode="group",
            title="ROC AUC by Model & Dataset",
        )
        fig_roc.update_layout(template="plotly_white")
        st.plotly_chart(fig_roc, width="stretch")

    with col_recall:
        fig_rec = px.bar(
            metrics_compare_df,
            x="Model",
            y="Recall",
            color="Dataset",
            barmode="group",
            title="Recall by Model & Dataset (at current threshold)",
        )
        fig_rec.update_layout(template="plotly_white")
        st.plotly_chart(fig_rec, width="stretch")

    st.write(
        """
Use this tab to talk about:
- How PCA vs raw features affect ROC AUC / PR AUC for each model (Logistic, RF, GB, XGBoost).
- Which model transfers best between the two feature spaces.
- Trade-offs in recall (fraud caught) vs precision (false alarms) across datasets.
"""
    )
