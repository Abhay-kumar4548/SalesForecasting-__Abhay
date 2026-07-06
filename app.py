"""
app.py — Streamlit Dashboard for the Sales Forecasting & Demand Intelligence System
Submitted by: Abhay Kumar | Domain: AI & Data Science (Week 3 & 4 Internship Project)

Run locally with:   streamlit run app.py
Deploy for free on: https://streamlit.io/cloud  (point it at this repo + this file)

This file is fully self-contained — it re-implements the lightweight parts of the
notebook's pipeline (feature engineering, XGBoost recursive forecasting, anomaly
detection, clustering) so the dashboard works even without re-running the notebook.
Only the XGBoost model is used live in the dashboard (SARIMA/Prophet comparison
numbers are loaded from model_comparison.csv, which the notebook saves) because
XGBoost is the fastest of the three to retrain on the fly for interactive filters.
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

sns.set_style("whitegrid")

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Sales Forecasting & Demand Intelligence", layout="wide")


# --------------------------------------------------------------------------- #
# Data loading & feature engineering (cached so it only runs once per session)
# --------------------------------------------------------------------------- #
@st.cache_data
def load_data():
    """Load the Superstore CSV and add the same time features used in the notebook."""
    data = pd.read_csv("train.csv")
    data["Order Date"] = pd.to_datetime(data["Order Date"], dayfirst=True)
    data["Ship Date"] = pd.to_datetime(data["Ship Date"], dayfirst=True)
    data["Year"] = data["Order Date"].dt.year
    data["Month"] = data["Order Date"].dt.month
    data["Quarter"] = data["Order Date"].dt.quarter

    def season_from_month(m):
        if m in [12, 1, 2]:
            return "Winter"
        elif m in [3, 4, 5]:
            return "Spring"
        elif m in [6, 7, 8]:
            return "Summer"
        return "Fall"

    data["Season"] = data["Month"].apply(season_from_month)
    return data


def season_from_month(m):
    """Standalone copy (also used inside forecasting helper, kept import-free)."""
    if m in [12, 1, 2]:
        return "Winter"
    elif m in [3, 4, 5]:
        return "Spring"
    elif m in [6, 7, 8]:
        return "Summer"
    return "Fall"


def build_supervised_features(series):
    """Same lag/rolling/calendar feature builder used in the notebook (Task 3)."""
    frame = series.to_frame("Sales").copy()
    frame["Lag1"] = frame["Sales"].shift(1)
    frame["Lag2"] = frame["Sales"].shift(2)
    frame["Lag3"] = frame["Sales"].shift(3)
    frame["RollingMean3"] = frame["Sales"].shift(1).rolling(3).mean()
    frame["Month"] = frame.index.month
    frame["Quarter"] = frame.index.quarter
    frame["Season"] = frame["Month"].apply(season_from_month)
    frame = pd.get_dummies(frame, columns=["Season"], drop_first=True)
    return frame.dropna()


def fit_xgb_and_forecast(history_series, steps):
    """Recursive multi-step XGBoost forecast — identical logic to the notebook (Task 3/4)."""
    feat_df = build_supervised_features(history_series)
    feature_cols = [c for c in feat_df.columns if c != "Sales"]
    X_train_xgb, y_train_xgb = feat_df[feature_cols], feat_df["Sales"]

    model = xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(X_train_xgb, y_train_xgb)

    working_series = history_series.copy()
    preds = []
    for _ in range(steps):
        next_date = working_series.index[-1] + pd.DateOffset(months=1)
        row = {
            "Lag1": working_series.iloc[-1],
            "Lag2": working_series.iloc[-2],
            "Lag3": working_series.iloc[-3],
            "RollingMean3": working_series.iloc[-3:].mean(),
            "Month": next_date.month,
            "Quarter": next_date.quarter,
        }
        season = season_from_month(next_date.month)
        for col in feature_cols:
            if col.startswith("Season_"):
                row[col] = 1 if col == f"Season_{season}" else 0
        row_df = pd.DataFrame([row])[feature_cols]
        pred = model.predict(row_df)[0]
        preds.append(pred)
        working_series.loc[next_date] = pred

    future_index = pd.date_range(history_series.index[-1] + pd.DateOffset(months=1),
                                  periods=steps, freq="MS")
    return pd.Series(preds, index=future_index)


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


df = load_data()

# --------------------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------------------- #
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)

# =========================================================================== #
# PAGE 1 — Sales Overview Dashboard
# =========================================================================== #
if page == "Sales Overview":
    st.title("📈 Sales Overview Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Total Sales by Year")
        yearly = df.groupby("Year")["Sales"].sum()
        fig, ax = plt.subplots()
        sns.barplot(x=yearly.index, y=yearly.values, palette="viridis", ax=ax)
        ax.set_ylabel("Total Sales ($)")
        st.pyplot(fig)

    with col2:
        st.subheader("Monthly Sales Trend")
        monthly = df.set_index("Order Date")["Sales"].resample("MS").sum()
        fig, ax = plt.subplots()
        monthly.plot(ax=ax)
        ax.set_ylabel("Sales ($)")
        st.pyplot(fig)

    st.subheader("Sales by Region & Category (interactive filters)")
    filt_col1, filt_col2 = st.columns(2)
    with filt_col1:
        region_filter = st.multiselect("Filter by Region", options=sorted(df["Region"].unique()),
                                         default=sorted(df["Region"].unique()))
    with filt_col2:
        category_filter = st.multiselect("Filter by Category", options=sorted(df["Category"].unique()),
                                           default=sorted(df["Category"].unique()))

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]
    pivot = filtered.groupby(["Region", "Category"])["Sales"].sum().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Total Sales ($)")
    ax.set_title("Sales by Region & Category")
    st.pyplot(fig)

    st.dataframe(pivot)

# =========================================================================== #
# PAGE 2 — Forecast Explorer
# =========================================================================== #
elif page == "Forecast Explorer":
    st.title("🔮 Forecast Explorer")
    st.caption("Forecasts are generated live using the XGBoost model — the model "
               "recommended for production in Task 3 of the notebook.")

    dim_choice = st.selectbox("Select dimension", ["Category", "Region"])
    if dim_choice == "Category":
        options = sorted(df["Category"].unique())
    else:
        options = sorted(df["Region"].unique())
    value_choice = st.selectbox(f"Select {dim_choice}", options)

    horizon = st.slider("Forecast horizon (months ahead)", min_value=1, max_value=3, value=3)

    subset = df[df[dim_choice] == value_choice]
    monthly_series = subset.set_index("Order Date")["Sales"].resample("MS").sum()
    monthly_series = monthly_series.asfreq("MS", fill_value=0)

    if len(monthly_series) < 8:
        st.warning("Not enough history for this selection to forecast reliably.")
    else:
        # Hold out last 3 months to compute live MAE/RMSE for this specific segment
        eval_horizon = min(3, len(monthly_series) // 4)
        train_seg = monthly_series.iloc[:-eval_horizon]
        test_seg = monthly_series.iloc[-eval_horizon:]
        test_pred = fit_xgb_and_forecast(train_seg, eval_horizon)

        seg_mae = mean_absolute_error(test_seg, test_pred)
        seg_rmse = np.sqrt(mean_squared_error(test_seg, test_pred))

        future_pred = fit_xgb_and_forecast(monthly_series, horizon)

        fig, ax = plt.subplots(figsize=(10, 5))
        monthly_series.plot(ax=ax, label="Actual")
        future_pred.plot(ax=ax, label="Forecast", marker="o", linestyle="--")
        ax.set_title(f"{value_choice} ({dim_choice}) — {horizon}-Month Forecast")
        ax.set_ylabel("Sales ($)")
        ax.legend()
        st.pyplot(fig)

        m1, m2 = st.columns(2)
        m1.metric("MAE (backtest)", f"${seg_mae:,.0f}")
        m2.metric("RMSE (backtest)", f"${seg_rmse:,.0f}")

        st.subheader("Forecast values")
        st.dataframe(future_pred.rename("Forecasted Sales").to_frame())

        st.caption("Overall model comparison (from notebook Task 3):")
        try:
            comparison_df = pd.read_csv("model_comparison.csv", index_col=0)
            st.dataframe(comparison_df)
        except FileNotFoundError:
            st.info("Run the notebook first to generate model_comparison.csv.")

# =========================================================================== #
# PAGE 3 — Anomaly Report
# =========================================================================== #
elif page == "Anomaly Report":
    st.title("🚨 Anomaly Report")

    weekly = df.set_index("Order Date")["Sales"].resample("W-MON").sum().to_frame("Sales")

    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    weekly["IsoAnomaly"] = iso_forest.fit_predict(weekly[["Sales"]])
    weekly["IsoAnomaly"] = weekly["IsoAnomaly"].map({-1: True, 1: False})

    ROLL_WINDOW = 8
    weekly["RollingMean"] = weekly["Sales"].rolling(ROLL_WINDOW, min_periods=1).mean()
    weekly["RollingStd"] = weekly["Sales"].rolling(ROLL_WINDOW, min_periods=1).std().fillna(0)
    weekly["ZScore"] = (weekly["Sales"] - weekly["RollingMean"]) / weekly["RollingStd"].replace(0, np.nan)
    weekly["ZAnomaly"] = weekly["ZScore"].abs() > 2

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly.index, weekly["Sales"], label="Weekly Sales")
    iso_pts = weekly[weekly["IsoAnomaly"]]
    z_pts = weekly[weekly["ZAnomaly"]]
    ax.scatter(iso_pts.index, iso_pts["Sales"], color="red", marker="X", s=100,
               label="Isolation Forest anomaly", zorder=5)
    ax.scatter(z_pts.index, z_pts["Sales"], color="green", marker="D", s=70,
               label="Z-Score anomaly", zorder=5)
    ax.legend()
    ax.set_title("Weekly Sales — Anomalies")
    st.pyplot(fig)

    st.subheader("Detected anomaly weeks")
    combined = weekly[weekly["IsoAnomaly"] | weekly["ZAnomaly"]][["Sales", "IsoAnomaly", "ZAnomaly"]]
    st.dataframe(combined)

# =========================================================================== #
# PAGE 4 — Product Demand Segments
# =========================================================================== #
elif page == "Product Demand Segments":
    st.title("📦 Product Demand Segments")

    subcat_monthly = (
        df.groupby(["Sub-Category", pd.Grouper(key="Order Date", freq="MS")])["Sales"]
          .sum().reset_index()
    )

    def subcat_features(group):
        monthly_vals = group.set_index("Order Date")["Sales"].asfreq("MS", fill_value=0)
        total_sales = monthly_vals.sum()
        yearly = monthly_vals.resample("YS").sum()
        yoy_growth = yearly.pct_change().mean() if len(yearly) > 1 else 0
        volatility = monthly_vals.std()
        return pd.Series({"TotalSalesVolume": total_sales, "YoYGrowthRate": yoy_growth,
                           "SalesVolatility": volatility})

    subcat_agg = subcat_monthly.groupby("Sub-Category").apply(subcat_features, include_groups=False)
    avg_order_value = df.groupby("Sub-Category")["Sales"].mean().rename("AvgOrderValue")
    subcat_agg = subcat_agg.join(avg_order_value).fillna(0)

    cluster_features = ["TotalSalesVolume", "YoYGrowthRate", "SalesVolatility", "AvgOrderValue"]
    X_scaled = StandardScaler().fit_transform(subcat_agg[cluster_features])

    k = st.slider("Number of clusters (K)", min_value=2, max_value=6, value=4)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    subcat_agg["Cluster"] = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    subcat_agg["PCA1"], subcat_agg["PCA2"] = coords[:, 0], coords[:, 1]

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=subcat_agg, x="PCA1", y="PCA2", hue="Cluster", palette="tab10", s=140, ax=ax)
    for name, row in subcat_agg.iterrows():
        ax.annotate(name, (row["PCA1"], row["PCA2"]), fontsize=8)
    ax.set_title("Sub-Category Demand Segments (PCA projection)")
    st.pyplot(fig)

    st.subheader("Sub-categories by cluster")
    st.dataframe(subcat_agg[["Cluster"] + cluster_features].sort_values("Cluster"))

st.sidebar.markdown("---")
st.sidebar.caption("Submitted by Abhay Kumar — AI & Data Science Internship, Week 3 & 4")
