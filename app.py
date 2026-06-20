import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, classification_report
from preprocess import load_and_clean, encode_features, add_features, get_features_and_target, split_and_scale

st.set_page_config(
    page_title="Churn Intelligence Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
[data-testid="metric-container"] {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 1rem;
}
h1, h2, h3 { color: #e6edf3 !important; }
.stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; }
.stTabs [data-baseweb="tab"] { color: #8b949e; }
.stTabs [aria-selected="true"] { color: #58a6ff !important; }
</style>
""", unsafe_allow_html=True)

# ── Load data & models ───────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")

@st.cache_data
def load_data():
    df_raw = load_and_clean(DATA_PATH)
    df     = encode_features(df_raw.copy())
    df     = add_features(df)
    return df_raw, df

@st.cache_resource
def load_models():
    models = {}
    for name in ["random_forest", "logistic_regression", "gradient_boosting"]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return models, scaler

@st.cache_data
def get_test_predictions():
    _, df = load_data()
    X, y  = get_features_and_target(df)
    _, X_test, _, y_test, _ = split_and_scale(X, y)
    models, scaler = load_models()
    results = {}
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly"]
    X_test_scaled = X_test.copy()
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])
    for name, model in models.items():
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        y_pred = model.predict(X_test_scaled)
        results[name] = {
            "y_prob": y_prob,
            "y_pred": y_pred,
            "y_test": y_test,
            "auc":    round(roc_auc_score(y_test, y_prob), 4),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "cm":     confusion_matrix(y_test, y_pred),
        }
    return results

df_raw, df = load_data()
models, scaler = load_models()
test_results = get_test_predictions()

PLOT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", margin=dict(t=10, b=10, l=10, r=10))
GRID = dict(gridcolor="#30363d")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📉 Churn Intelligence")
    st.markdown("*Customer Analytics Dashboard*")
    st.divider()
    page = st.radio("", ["Overview", "Exploratory Analysis",
                         "Model Performance", "Risk Predictor"],
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"Dataset: {len(df_raw):,} customers")
    st.caption("Telco Customer Churn · Kaggle")
    st.divider()
    st.markdown("**Built by Arij Achouri**")
    st.caption("Research Master's — Data Science")

# ── PAGE 1: OVERVIEW ─────────────────────────────────────────────────────────
if page == "Overview":
    st.title("Customer Churn Intelligence Dashboard")
    st.markdown("Predictive analytics for customer retention, churn risk, and revenue impact.")

    churn_rate   = df_raw["Churn"].map({"Yes": 1, "No": 0}).mean()
    churned_n    = (df_raw["Churn"] == "Yes").sum()
    rev_at_risk  = df_raw[df_raw["Churn"] == "Yes"]["MonthlyCharges"].sum() * 12 / 1e6
    best_auc     = max(r["auc"] for r in test_results.values())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers",      f"{len(df_raw):,}")
    c2.metric("Churn Rate",           f"{churn_rate:.1%}")
    c3.metric("Customers at Risk",    f"{churned_n:,}")
    c4.metric("Annual Revenue at Risk", f"${rev_at_risk:.2f}M")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn distribution")
        vc  = df_raw["Churn"].value_counts()
        fig = go.Figure(go.Pie(
            labels=vc.index, values=vc.values,
            marker_colors=["#58a6ff", "#f85149"],
            hole=0.55, textinfo="label+percent"
        ))
        fig.update_layout(**PLOT, height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn rate by contract type")
        ct = df_raw.copy()
        ct["Churn_bin"] = (ct["Churn"] == "Yes").astype(int)
        ct = ct.groupby("Contract")["Churn_bin"].mean().reset_index()
        ct["Churn Rate %"] = (ct["Churn_bin"] * 100).round(1)
        fig2 = px.bar(ct, x="Contract", y="Churn Rate %",
                      color="Churn Rate %",
                      color_continuous_scale=["#58a6ff", "#f85149"],
                      text="Churn Rate %")
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(**PLOT, height=300, coloraxis_showscale=False,
                           xaxis=GRID, yaxis=GRID)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Churn rate by tenure — where customers are most at risk")
    tmp = df_raw.copy()
    tmp["Churn_bin"] = (tmp["Churn"] == "Yes").astype(int)
    tmp["tenure_bucket"] = pd.cut(tmp["tenure"],
        bins=[0,6,12,24,48,72], labels=["0–6m","6–12m","1–2yr","2–4yr","4–6yr"])
    tb = tmp.groupby("tenure_bucket", observed=True)["Churn_bin"].mean().reset_index()
    fig3 = px.line(tb, x="tenure_bucket", y="Churn_bin", markers=True,
                   labels={"Churn_bin": "Churn Rate", "tenure_bucket": "Tenure"},
                   color_discrete_sequence=["#58a6ff"])
    fig3.update_traces(line_width=2.5, marker_size=9)
    fig3.update_layout(**PLOT, height=280,
                       yaxis=dict(tickformat=".0%", **GRID), xaxis=GRID)
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Customers in their first 6 months churn at the highest rate — early engagement is highest ROI.")

# ── PAGE 2: EDA ───────────────────────────────────────────────────────────────
elif page == "Exploratory Analysis":
    st.title("Exploratory Data Analysis")
    tmp = df_raw.copy()
    tmp["Churn_bin"] = (tmp["Churn"] == "Yes").astype(int)

    tab1, tab2 = st.tabs(["Services & Demographics", "Financials"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Churn by internet service")
            ig = tmp.groupby("InternetService")["Churn_bin"].mean().reset_index()
            fig = px.bar(ig, x="InternetService", y="Churn_bin",
                         color="Churn_bin", color_continuous_scale=["#58a6ff","#f85149"],
                         labels={"Churn_bin":"Churn Rate"})
            fig.update_layout(**PLOT, height=300, coloraxis_showscale=False,
                              yaxis=dict(tickformat=".0%",**GRID), xaxis=GRID)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.subheader("Churn by payment method")
            pm = tmp.groupby("PaymentMethod")["Churn_bin"].mean().reset_index()
            fig2 = px.bar(pm, x="Churn_bin", y="PaymentMethod", orientation="h",
                          color="Churn_bin", color_continuous_scale=["#58a6ff","#f85149"],
                          labels={"Churn_bin":"Churn Rate"})
            fig2.update_layout(**PLOT, height=300, coloraxis_showscale=False,
                               xaxis=dict(tickformat=".0%",**GRID), yaxis=GRID)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Senior citizens vs churn")
        sc = tmp.groupby(["SeniorCitizen","Churn"]).size().reset_index(name="count")
        sc["SeniorCitizen"] = sc["SeniorCitizen"].map({0:"Non-Senior",1:"Senior"})
        fig3 = px.bar(sc, x="SeniorCitizen", y="count", color="Churn",
                      barmode="group",
                      color_discrete_map={"Yes":"#f85149","No":"#58a6ff"})
        fig3.update_layout(**PLOT, height=280, xaxis=GRID, yaxis=GRID)
        st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Monthly charges distribution")
            fig = px.histogram(tmp, x="MonthlyCharges", color="Churn",
                               nbins=40, barmode="overlay", opacity=0.75,
                               color_discrete_map={"Yes":"#f85149","No":"#58a6ff"})
            fig.update_layout(**PLOT, height=320, xaxis=GRID, yaxis=GRID)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.subheader("Tenure vs monthly charges")
            sample = tmp.sample(min(1000, len(tmp)), random_state=42)
            fig2 = px.scatter(sample, x="tenure", y="MonthlyCharges",
                              color="Churn", opacity=0.6,
                              color_discrete_map={"Yes":"#f85149","No":"#58a6ff"})
            fig2.update_layout(**PLOT, height=320, xaxis=GRID, yaxis=GRID)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Monthly revenue at risk by contract type")
        rev = tmp[tmp["Churn"]=="Yes"].groupby("Contract")["MonthlyCharges"].sum().reset_index()
        rev.columns = ["Contract","Revenue at Risk ($)"]
        fig3 = px.bar(rev, x="Contract", y="Revenue at Risk ($)",
                      color_discrete_sequence=["#f85149"])
        fig3.update_layout(**PLOT, height=280, xaxis=GRID, yaxis=GRID)
        st.plotly_chart(fig3, use_container_width=True)

# ── PAGE 3: MODEL PERFORMANCE ─────────────────────────────────────────────────
elif page == "Model Performance":
    st.title("Model Performance & Evaluation")
    st.markdown("Comparing Random Forest, Logistic Regression, and Gradient Boosting on the held-out test set.")

    summary = pd.DataFrame([{
        "Model":              name.replace("_"," ").title(),
        "AUC-ROC":            f"{r['auc']:.4f}",
        "Accuracy":           f"{r['report']['accuracy']:.2%}",
        "Precision (churn)":  f"{r['report']['1']['precision']:.2%}",
        "Recall (churn)":     f"{r['report']['1']['recall']:.2%}",
        "F1 (churn)":         f"{r['report']['1']['f1-score']:.2%}",
    } for name, r in test_results.items()])
    st.dataframe(summary, hide_index=True, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("ROC curves — all models")
        fig = go.Figure()
        colors = ["#58a6ff","#3fb950","#f78166"]
        for (name, r), color in zip(test_results.items(), colors):
            fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                name=f"{name.replace('_',' ').title()} (AUC={r['auc']:.3f})",
                line=dict(color=color, width=2)
            ))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
            line=dict(color="#484f58", dash="dash"), showlegend=False))
        fig.update_layout(**PLOT, height=380,
            xaxis=dict(title="False Positive Rate", **GRID),
            yaxis=dict(title="True Positive Rate", **GRID),
            legend=dict(bgcolor="rgba(0,0,0,0)", x=0.35, y=0.12))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Confusion matrix — Gradient Boosting")
        cm = test_results["gradient_boosting"]["cm"]
        fig2 = px.imshow(cm, text_auto=True,
                         x=["No Churn","Churn"], y=["No Churn","Churn"],
                         color_continuous_scale=["#0d1117","#58a6ff"],
                         labels=dict(x="Predicted", y="Actual"))
        fig2.update_layout(**PLOT, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Feature importances — Random Forest")
    rf  = models["random_forest"]
    _, df_enc = load_data()
    X, _ = get_features_and_target(df_enc)
    feat_imp = (pd.DataFrame({"Feature": X.columns,
                               "Importance": rf.feature_importances_})
                .sort_values("Importance", ascending=False)
                .head(12))
    feat_imp["Feature"] = feat_imp["Feature"].str.replace("_"," ").str.title()
    fig3 = px.bar(feat_imp, x="Importance", y="Feature", orientation="h",
                  color="Importance", color_continuous_scale=["#161b22","#58a6ff"])
    fig3.update_layout(**PLOT, coloraxis_showscale=False, height=400,
                       yaxis=dict(autorange="reversed", **GRID), xaxis=GRID)
    st.plotly_chart(fig3, use_container_width=True)

# ── PAGE 4: RISK PREDICTOR ────────────────────────────────────────────────────
elif page == "Risk Predictor":
    st.title("Individual Customer Risk Predictor")
    st.markdown("Enter a customer profile to get a real-time churn probability from the trained Gradient Boosting model.")

    col1, col2, col3 = st.columns(3)
    with col1:
        tenure          = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly charges ($)", 18.0, 120.0, 65.0, step=0.5)
        senior          = st.selectbox("Senior citizen", ["No","Yes"])
        partner         = st.selectbox("Partner", ["Yes","No"])
        dependents      = st.selectbox("Dependents", ["Yes","No"])
    with col2:
        contract        = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
        internet        = st.selectbox("Internet service", ["DSL","Fiber optic","No"])
        payment         = st.selectbox("Payment method", ["Electronic check","Mailed check",
                                        "Bank transfer (automatic)","Credit card (automatic)"])
        paperless       = st.selectbox("Paperless billing", ["Yes","No"])
        phone           = st.selectbox("Phone service", ["Yes","No"])
    with col3:
        multiple        = st.selectbox("Multiple lines", ["Yes","No","No phone service"])
        online_sec      = st.selectbox("Online security", ["Yes","No","No internet service"])
        online_bak      = st.selectbox("Online backup", ["Yes","No","No internet service"])
        device_prot     = st.selectbox("Device protection", ["Yes","No","No internet service"])
        tech_support    = st.selectbox("Tech support", ["Yes","No","No internet service"])
        streaming_tv    = st.selectbox("Streaming TV", ["Yes","No","No internet service"])
        streaming_mov   = st.selectbox("Streaming movies", ["Yes","No","No internet service"])

    if st.button("Predict churn risk", use_container_width=True, type="primary"):
        total_charges = tenure * monthly_charges

        # Build a row that matches the training schema exactly
        row = {
            "gender": 1,  # neutral default
            "SeniorCitizen":    1 if senior == "Yes" else 0,
            "Partner":          1 if partner == "Yes" else 0,
            "Dependents":       1 if dependents == "Yes" else 0,
            "tenure":           tenure,
            "PhoneService":     1 if phone == "Yes" else 0,
            "MultipleLines":    1 if multiple == "Yes" else 0,
            "OnlineSecurity":   1 if online_sec == "Yes" else 0,
            "OnlineBackup":     1 if online_bak == "Yes" else 0,
            "DeviceProtection": 1 if device_prot == "Yes" else 0,
            "TechSupport":      1 if tech_support == "Yes" else 0,
            "StreamingTV":      1 if streaming_tv == "Yes" else 0,
            "StreamingMovies":  1 if streaming_mov == "Yes" else 0,
            "Contract":         {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract],
            "PaperlessBilling": 1 if paperless == "Yes" else 0,
            "MonthlyCharges":   monthly_charges,
            "TotalCharges":     total_charges,
            # InternetService one-hot
            "Internet_DSL":         1 if internet == "DSL" else 0,
            "Internet_Fiber_optic": 1 if internet == "Fiber optic" else 0,
            "Internet_No":          1 if internet == "No" else 0,
            # PaymentMethod one-hot
            "Pay_Electronic_check":            1 if payment == "Electronic check" else 0,
            "Pay_Mailed_check":                1 if payment == "Mailed check" else 0,
            "Pay_Bank_transfer_automatic":     1 if payment == "Bank transfer (automatic)" else 0,
            "Pay_Credit_card_automatic":       1 if payment == "Credit card (automatic)" else 0,
            # Engineered features
            "avg_monthly":  monthly_charges if tenure == 0 else total_charges / tenure,
            "tenure_group": int(pd.cut([tenure], bins=[0,12,24,48,72],
                                       labels=[0,1,2,3], include_lowest=True)[0]),
            "high_bill":    1 if monthly_charges > df_raw["MonthlyCharges"].median() else 0,
        }

        X_input = pd.DataFrame([row])

        # Scale numeric columns
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly"]
        X_scaled = X_input.copy()
        X_scaled[num_cols] = scaler.transform(X_input[num_cols])

        # Reorder columns to match training
        _, df_enc = load_data()
        X_train_cols, _ = get_features_and_target(df_enc)
        X_scaled = X_scaled[X_train_cols.columns]

        gb_model = models["gradient_boosting"]
        prob     = gb_model.predict_proba(X_scaled)[0][1]
        risk_pct = round(prob * 100, 1)

        st.divider()
        color = "#f85149" if risk_pct > 60 else "#f0a500" if risk_pct > 35 else "#3fb950"
        label = "HIGH RISK" if risk_pct > 60 else "MEDIUM RISK" if risk_pct > 35 else "LOW RISK"

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn probability",      f"{risk_pct}%")
        m2.metric("Risk level",             label)
        m3.metric("Annual revenue at risk", f"${monthly_charges * 12:,.0f}")

        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=risk_pct,
            title={"text": "Churn risk score", "font": {"color": "#e6edf3"}},
            gauge={
                "axis": {"range": [0,100], "tickcolor": "#8b949e"},
                "bar":  {"color": color},
                "bgcolor": "#161b22",
                "steps": [
                    {"range": [0,  35], "color": "#0d3321"},
                    {"range": [35, 60], "color": "#3d2b00"},
                    {"range": [60,100], "color": "#3d0c0c"},
                ],
            },
            number={"suffix": "%", "font": {"color": color, "size": 36}}
        ))
        fig.update_layout(**PLOT, height=300)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recommended actions")
        actions = []
        if contract == "Month-to-month":
            actions.append("📋 Offer a discounted annual or 2-year contract to increase stickiness.")
        if internet == "Fiber optic" and tech_support == "No":
            actions.append("🛠️ Proactively offer tech support — Fiber Optic customers without support churn at 2× rate.")
        if tenure < 6:
            actions.append("🎯 Customer is in the highest-risk tenure window (0–6 months). Trigger an onboarding check-in.")
        if payment == "Electronic check":
            actions.append("💳 Electronic check payers have the highest churn rate — incentivise auto-pay migration.")
        if not actions:
            actions.append("✅ This customer profile is low-risk. Standard retention cadence is sufficient.")
        for a in actions:
            st.info(a)
