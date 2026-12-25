"""
ChurnGuard AI — Streamlit Web App
====================================
Interactive demo for the Customer Churn ML project. Loads the modular
pipeline from `models/compare_models.py` (tunes + fits all 5 models with
GridSearchCV) once at startup, then exposes:

    Tab 1  Predict     — single-customer churn probability via sliders
    Tab 2  Dataset     — synthetic data overview + feature-by-churn plot
    Tab 3  Model Analysis — comparison table, ROC-AUC bar chart,
                                feature importances, confusion matrix

Slider bounds come from `utils/params.json` so they always match the
real-data ranges used for synthetic generation.

Run from the repo root:
    streamlit run app.py
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from models.compare_models import build_models


PARAMS_PATH = 'utils/params.json'


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="ChurnGuard AI", layout="wide")
st.title("ChurnGuard AI")
st.caption("Telecom Customer Churn Prediction — ML Consulting POC")


# ── Cached build (runs once per session) ─────────────────────────────────────
@st.cache_resource(show_spinner="Tuning and fitting 5 models …")
def _build():
    return build_models(verbose=False)


@st.cache_resource
def _params():
    with open(PARAMS_PATH, 'r') as f:
        return json.load(f)


bundle = _build()
params = _params()
models   = bundle['fitted']
scaler   = bundle['scaler']
df       = bundle['df']
X        = bundle['X']
features = bundle['feature_names']
metrics  = bundle['metrics']
tuned    = bundle['tuned']


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox("Active ML model", list(models.keys()))
    st.caption(f"Tuned params: `{tuned[selected_model]}`")
    st.divider()
    st.markdown("**About**")
    st.markdown(
        "POC trained on **300 synthetic samples** generated to mimic the "
        "real Telecom Churn dataset from Kaggle. Five classifiers are "
        "tuned with GridSearchCV (5-fold, scoring=roc_auc)."
    )
    st.markdown("[Original dataset on Kaggle]"
                "(https://www.kaggle.com/datasets/barun2104/telecom-churn)")


# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Predict", "Dataset", "Model Analysis"])


# ── TAB 1 — Predict ─────────────────────────────────────────────────────────
def _slider_bounds(feat, fallback_min, fallback_max):
    """Read (min, max) for a feature from params.json, falling back if absent."""
    p = params.get(feat, {})
    return float(p.get('min', fallback_min)), float(p.get('max', fallback_max))


with tab1:
    st.subheader("Enter customer profile")

    aw_min, aw_max = _slider_bounds('AccountWeeks', 1, 243)
    dm_min, dm_max = _slider_bounds('DayMins', 0.0, 351.0)
    dc_min, dc_max = _slider_bounds('DayCalls', 0, 165)
    mc_min, mc_max = _slider_bounds('MonthlyCharge', 14.0, 111.3)
    of_min, of_max = _slider_bounds('OverageFee', 0.0, 18.19)
    du_min, du_max = _slider_bounds('DataUsage', 0.0, 5.4)

    c1, c2, c3 = st.columns(3)
    with c1:
        account_weeks    = st.slider("Account age (weeks)",
                                     int(aw_min), int(aw_max), 100)
        contract_renewal = st.radio("Contract renewed?", [1, 0],
                                    format_func=lambda x: "Yes" if x else "No")
        data_plan        = st.radio("Has data plan?", [0, 1],
                                    format_func=lambda x: "Yes" if x else "No")
    with c2:
        data_usage       = st.slider("Data usage (GB/month)",
                                     du_min, du_max, 0.0, 0.1,
                                     disabled=(data_plan == 0))
        cust_serv_calls  = st.slider("Customer service calls", 0, 9, 1)
        day_mins         = st.slider("Avg. daytime minutes",
                                     dm_min, dm_max, 180.0, 1.0)
    with c3:
        day_calls        = st.slider("Avg. daytime calls",
                                     int(dc_min), int(dc_max), 100)
        monthly_charge   = st.slider("Monthly charge (€)",
                                     mc_min, mc_max, 56.0, 0.5)
        overage_fee      = st.slider("Largest overage fee (€)",
                                     of_min, of_max, 10.0, 0.1)

    st.divider()

    if st.button("Predict Churn Risk", type="primary", width='stretch'):
        # Column order must match feature_names from build_models()
        inp = pd.DataFrame([[account_weeks, contract_renewal, data_plan, data_usage,
                             cust_serv_calls, day_mins, day_calls,
                             monthly_charge, overage_fee]],
                           columns=features)
        inp_sc = scaler.transform(inp)
        prob = models[selected_model].predict_proba(inp_sc)[0][1]

        r1, r2, r3 = st.columns(3)
        with r1:
            if prob >= 0.5:
                st.error(f"**HIGH CHURN RISK**\n\n**{prob:.1%}** probability of churning")
            elif prob >= 0.25:
                st.warning(f"**MEDIUM RISK**\n\n**{prob:.1%}** probability of churning")
            else:
                st.success(f"**LOW CHURN RISK**\n\n**{prob:.1%}** probability of churning")
        with r2:
            avg = df['Churn'].mean()
            st.metric("Churn Probability", f"{prob:.1%}",
                      delta=f"{(prob - avg):+.1%} vs dataset avg",
                      delta_color="inverse")
        with r3:
            st.metric("Model used", selected_model)


# ── TAB 2 — Dataset ─────────────────────────────────────────────────────────
with tab2:
    st.subheader("Synthetic Dataset Overview")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Samples", len(df))
    m2.metric("Features", df.shape[1] - 1)
    m3.metric("Churned", int(df['Churn'].sum()))
    m4.metric("Churn Rate", f"{df['Churn'].mean():.1%}")

    st.dataframe(df.head(30), width='stretch')

    st.divider()
    st.subheader("Feature distribution by Churn")
    feat = st.selectbox("Select feature", features)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    df[df['Churn'] == 0][feat].hist(ax=ax, alpha=0.65, bins=25,
                                    color='steelblue', label='No Churn')
    df[df['Churn'] == 1][feat].hist(ax=ax, alpha=0.65, bins=25,
                                    color='tomato', label='Churn')
    ax.set_title(f'{feat} — by Churn', fontweight='bold')
    ax.legend()
    st.pyplot(fig, width='stretch')


# ── TAB 3 — Model Analysis ──────────────────────────────────────────────────
with tab3:
    st.subheader("Model Performance Comparison")

    rows = []
    for name, m in models.items():
        r = metrics[name]
        rows.append({
            'Model':      name,
            'Accuracy':   f"{r['accuracy']:.3f}",
            'ROC-AUC':    f"{r['roc_auc']:.3f}",
            'CV ROC-AUC': f"{r['cv_mean']:.3f} ± {r['cv_std']:.3f}",
            'Best Params': str(tuned[name]),
        })
    res_df = pd.DataFrame(rows).sort_values('ROC-AUC', ascending=False)
    st.dataframe(res_df, width='stretch', hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    roc_vals = res_df['ROC-AUC'].astype(float)
    colors = ['#4CAF50' if v == roc_vals.max() else '#2196F3' for v in roc_vals]
    bars = ax.barh(res_df['Model'], roc_vals, color=colors, edgecolor='white')
    ax.set_xlabel('ROC-AUC Score (test set)')
    ax.set_title('Model Comparison — ROC-AUC', fontweight='bold')
    ax.set_xlim(0.45, 1.05)
    for bar, score in zip(bars, roc_vals):
        ax.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height() / 2,
                f'{score:.3f}', va='center', fontweight='bold')
    st.pyplot(fig, width='stretch')

    st.divider()

    # Feature importance — only Decision Tree exposes feature_importances_.
    # LR exposes coefficients (different scale, separate sub-section).
    sub_a, sub_b = st.columns(2)
    with sub_a:
        st.subheader("Feature importance — Decision Tree")
        dt = models['Decision Tree']
        fi = pd.Series(dt.feature_importances_, index=features).sort_values()
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fi.plot(kind='barh', color='steelblue', ax=ax2)
        ax2.set_xlabel('Importance')
        st.pyplot(fig2, width='stretch')

    with sub_b:
        st.subheader("Coefficients — Logistic Regression")
        lr_model = models['Logistic Regression']
        coef = pd.Series(lr_model.coef_[0], index=features).sort_values()
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        colors2 = ['tomato' if v > 0 else 'steelblue' for v in coef.values]
        ax3.barh(coef.index, coef.values, color=colors2, edgecolor='white')
        ax3.axvline(0, color='black', linewidth=0.8)
        ax3.set_xlabel('Coefficient (log-odds)')
        st.pyplot(fig3, width='stretch')

    st.divider()

    st.subheader(f"Confusion matrix — {selected_model} (test set)")
    r = metrics[selected_model]
    cm = confusion_matrix(r['y_test'], r['y_pred'])
    fig4, ax4 = plt.subplots(figsize=(4, 3))
    ConfusionMatrixDisplay(cm, display_labels=['No Churn', 'Churn']).plot(
        ax=ax4, colorbar=False, cmap='Blues')
    ax4.set_title(selected_model, fontweight='bold')
    st.pyplot(fig4)
