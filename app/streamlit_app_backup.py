
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve
)
from datetime import datetime
import shap

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

h1, h2, h3 {
    color: #e2e8f0;
}

.metric-card {
    background: linear-gradient(135deg, #17243a, #111c30);
    padding: 20px;
    border: 1px solid #263b57;
    border-radius: 12px;
    margin-bottom: 12px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #38bdf8;
    font-size: 27px;
    font-weight: 700;
}

.section-title {
    color: #38bdf8;
    font-size: 19px;
    font-weight: 600;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
    config = joblib.load("models/model_config.pkl")
    return model, preprocessor, config

model, preprocessor, config = load_artifacts()
# ==============================
# SHAP EXPLAINABILITY
# ==============================

@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = load_shap_explainer(model)
# Load test data for model evaluation
X_test = joblib.load("data/processed/X_test.pkl")
y_test = joblib.load("data/processed/y_test.pkl")

# Generate predictions
y_proba = model.predict_proba(X_test)[:, 1]
threshold = config["threshold"]
y_pred = (y_proba >= threshold).astype(int)
# ==========================================
# PREDICTION HISTORY
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ INDUSTRIAL AI")
st.sidebar.caption("PREDICTIVE MAINTENANCE SYSTEM")

st.sidebar.divider()

st.sidebar.subheader("Model Information")
st.sidebar.metric("Selected Model", config["model_name"])
st.sidebar.metric("Decision Threshold", f'{config["threshold"]:.0%}')

st.sidebar.divider()

st.sidebar.markdown("### Project Overview")
st.sidebar.write(
    "An AI-powered system designed to predict "
    "potential industrial machine failures using "
    "machine learning and sensor data."
)

st.sidebar.markdown("### Technologies")
st.sidebar.write(
    "Python • Scikit-learn • XGBoost • Streamlit • Plotly"
)

st.sidebar.divider()
st.sidebar.caption("Dataset: AI4I 2020 Predictive Maintenance")

# ==========================================
# HEADER
# ==========================================

st.title("⚙️ Predictive Maintenance AI")
st.caption("INTELLIGENT INDUSTRIAL MACHINE MONITORING PLATFORM")

st.divider()

# ==========================================
# TOP KPI SECTION
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL</div>
        <div class="metric-value">XGBoost</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">TEST ACCURACY</div>
        <div class="metric-value">97.73%</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">FAILURE RECALL</div>
        <div class="metric-value">74.51%</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ==========================================
# MACHINE INPUTS
# ==========================================

st.markdown(
    '<div class="section-title">🔧 Machine Operating Parameters</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    air_temp = st.number_input(
        "Air Temperature [K]",
        min_value=290.0, max_value=310.0,
        value=300.0, step=0.1
    )

    process_temp = st.number_input(
        "Process Temperature [K]",
        min_value=300.0, max_value=320.0,
        value=310.0, step=0.1
    )

with col2:
    rotational_speed = st.number_input(
        "Rotational Speed [rpm]",
        min_value=1000, max_value=3000,
        value=1500
    )

    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0, max_value=100.0,
        value=40.0, step=0.1
    )

with col3:
    tool_wear = st.number_input(
        "Tool Wear [min]",
        min_value=0, max_value=300,
        value=100
    )

    product_type = st.selectbox(
        "Product Type",
        ["L", "M", "H"]
    )

st.divider()

# ==========================================
# PREDICTION
# ==========================================

# ==============================
# MODEL PERFORMANCE DASHBOARD
# ==============================

st.divider()
st.markdown("## 🎯 Model Performance Dashboard")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
avg_precision = average_precision_score(y_test, y_proba)

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("Precision", f"{precision:.2%}")
col3.metric("Recall", f"{recall:.2%}")

col4, col5, col6 = st.columns(3)

col4.metric("F1-Score", f"{f1:.2%}")
col5.metric("ROC-AUC", f"{roc_auc:.3f}")
col6.metric("Average Precision", f"{avg_precision:.3f}")

if st.button("🚀 ANALYZE MACHINE", type="primary", use_container_width=True):

    input_data = pd.DataFrame([{
        "Type": product_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    processed_data = preprocessor.transform(input_data)
    
    
        # SHAP LOCAL EXPLANATION
    shap_values = explainer(processed_data)

    shap_contributions = shap_values.values[0]

    feature_names = preprocessor.get_feature_names_out()

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": shap_contributions,
        "Sensor Value": [
            air_temp,
            process_temp,
            rotational_speed,
            torque,
            tool_wear,
            product_type == "H",
            product_type == "L",
            product_type == "M"
        ]
    })

    shap_df["Feature"] = (
        shap_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    shap_df["Absolute Impact"] = shap_df["SHAP Value"].abs()

    shap_df = shap_df.sort_values(
        by="Absolute Impact",
        ascending=True
    )

    probability = model.predict_proba(processed_data)[0, 1]
    threshold = config["threshold"]
    prediction = int(probability >= threshold)

   

    # MACHINE RISK ASSESSMENT

    if probability < 0.30:
        risk_level = "LOW"
        risk_message = "Continue routine monitoring."

    elif probability < 0.70:
        risk_level = "MEDIUM"
        risk_message = "Schedule a preventive maintenance inspection."

    else:
        risk_level = "HIGH"
        risk_message = "Prioritize machine inspection."

    # PERSONALIZED MAINTENANCE RECOMMENDATIONS

    recommendations = []

    if tool_wear >= 200:
        recommendations.append(
            "High tool wear detected: inspect or consider replacing the tool."
        )

    if torque >= 55:
        recommendations.append(
            "High torque detected: inspect mechanical load and transmission."
        )

    if rotational_speed <= 1300:
        recommendations.append(
            "Low rotational speed: inspect the motor and rotational system."
        )
    elif rotational_speed >= 2500:
        recommendations.append(
            "High rotational speed: check motor operating conditions."
        )

    if air_temp >= 307 or process_temp >= 317:
        recommendations.append(
            "Elevated temperature: inspect cooling and thermal conditions."
        )

    if recommendations:
        maintenance_recommendation = (
            risk_message + " " + " ".join(recommendations)
        )
    else:
        maintenance_recommendation = (
            risk_message + " No specific sensor warning detected."
        )



        # Save prediction to history
    st.session_state.prediction_history.append({
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Product Type": product_type,
        "Air Temperature [K]": air_temp,
        "Process Temperature [K]": process_temp,
        "Rotational Speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool Wear [min]": tool_wear,
        "Failure Probability": round(probability * 100, 2),
        "Risk Level": risk_level,
        "Maintenance Recommendation": maintenance_recommendation,
        "Prediction": "Failure" if prediction == 1 else "Normal"
    })
        # ==============================
    # MAINTENANCE ALERT GENERATION
    # ==============================

    if risk_level == "HIGH":

        st.error(
            "🚨 HIGH PRIORITY MAINTENANCE ALERT"
        )

        st.warning(
            f"Machine failure probability: {probability:.2%}"
        )

        st.info(
            maintenance_recommendation
        )

    elif risk_level == "MEDIUM":

        st.warning(
            "⚠️ PREVENTIVE MAINTENANCE ALERT"
        )

        st.info(
            maintenance_recommendation
        )

    st.markdown("## 📊 Machine Health Analysis")

    result_col1, result_col2 = st.columns([1, 1])

    # RISK GAUGE

    with result_col1:

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Failure Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8"},
                "steps": [
                    {"range": [0, threshold * 100],
                     "color": "#123b36"},
                    {"range": [threshold * 100, 100],
                     "color": "#512b32"}
                ],
                "threshold": {
                    "line": {"color": "#facc15", "width": 4},
                    "thickness": 0.8,
                    "value": threshold * 100
                }
            }
        ))

        gauge.update_layout(
            height=300,
            paper_bgcolor="#0b1120",
            font={"color": "#e2e8f0"}
        )

        st.plotly_chart(gauge, use_container_width=True)

    # PREDICTION STATUS

    with result_col2:

        st.markdown("### Prediction Status")

        if prediction == 1:
            st.error("⚠️ HIGH FAILURE RISK")
            st.write(
                "The model predicts a potential machine failure."
            )
            st.warning(
                "A machine inspection may be appropriate."
            )
        else:
            st.success("✅ LOW FAILURE RISK")
            st.write(
                "The predicted failure probability is below "
                "the decision threshold."
            )

        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.0f}%"
        )

        st.metric(
            "Predicted Class",
            "Failure" if prediction == 1 else "Normal"
        )

    # MACHINE RISK ASSESSMENT DISPLAY

    st.divider()
    st.markdown("### 🛡️ Machine Risk Assessment")

    risk_col1, risk_col2 = st.columns([1, 2])

    with risk_col1:
        if risk_level == "LOW":
            st.success("🟢 LOW RISK")
        elif risk_level == "MEDIUM":
            st.warning("🟠 MEDIUM RISK")
        else:
            st.error("🔴 HIGH RISK")

        st.metric("Failure Probability", f"{probability:.2%}")

    with risk_col2:
        st.markdown("#### 🔧 Maintenance Recommendation")
        st.info(maintenance_recommendation)

        # ==============================
    # SHAP LOCAL EXPLANATION DISPLAY
    # ==============================

    st.divider()
    st.markdown("### 🧠 Why did the AI make this prediction?")

    fig_shap = go.Figure(
        go.Bar(
            x=shap_df["SHAP Value"],
            y=shap_df["Feature"],
            orientation="h",
            marker=dict(
                color=[
                    "#00CC96" if value < 0 else "#EF553B"
                    for value in shap_df["SHAP Value"]
                ]
            ),
            text=shap_df["SHAP Value"].apply(
                lambda x: f"{x:+.3f}"
            ),
            textposition="outside",
            customdata=shap_df[["Sensor Value"]],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "SHAP Contribution: %{x:.4f}<br>"
                "Sensor Value: %{customdata[0]}<extra></extra>"
            )
        )
    )
    fig_shap.update_layout(
        template="plotly_dark",
        title="SHAP Feature Contributions",
        xaxis_title="Contribution to Model Output",
        yaxis_title="Machine Parameters",
        height=450,
        showlegend=False
    )

    st.plotly_chart(
        fig_shap,
        use_container_width=True
    )

    st.caption(
        "Positive SHAP values push the prediction toward machine failure; "
        "negative values push it toward normal operation."
    )
    # INPUT SUMMARY

    st.divider()
    st.markdown("### Machine Parameters Summary")

    st.dataframe(
        input_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Predictions are based on the AI4I 2020 synthetic dataset. "
        "This system is a demonstration and is not validated "
        "for direct industrial safety decisions."
    )

else:
    st.info(
        "Enter machine operating parameters and click "
        "'ANALYZE MACHINE' to generate a prediction."
    )


# ==========================================
# SENSOR ANALYTICS
# ==========================================

st.divider()
st.markdown("## 🎯 Model Performance Dashboard")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
avg_precision = average_precision_score(y_test, y_proba)

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("Precision", f"{precision:.2%}")
col3.metric("Recall", f"{recall:.2%}")

col4, col5, col6 = st.columns(3)

col4.metric("F1-Score", f"{f1:.2%}")
col5.metric("ROC-AUC", f"{roc_auc:.3f}")
col6.metric("Average Precision", f"{avg_precision:.3f}")

# Confusion Matrix
st.markdown("### 🔍 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig_cm = go.Figure(
    data=go.Heatmap(
        z=cm,
        x=["Predicted Normal", "Predicted Failure"],
        y=["Actual Normal", "Actual Failure"],
        text=cm,
        texttemplate="%{text}",
        colorscale=[
            [0, "#102A43"],
            [1, "#00D4FF"]
        ],
        showscale=True
    )
)

fig_cm.update_layout(
    template="plotly_dark",
    height=450,
    title="Actual vs Predicted Machine Conditions",
    xaxis_title="Predicted Class",
    yaxis_title="Actual Class",
    font=dict(size=13)
)

st.plotly_chart(fig_cm, use_container_width=True)

# ROC Curve
st.markdown("### 📈 ROC Curve")

fpr, tpr, thresholds_roc = roc_curve(y_test, y_proba)

fig_roc = go.Figure()

fig_roc.add_trace(go.Scatter(
    x=fpr,
    y=tpr,
    mode="lines",
    name=f"XGBoost (AUC = {roc_auc:.3f})",
    line=dict(color="#00D4FF", width=3)
))

fig_roc.add_trace(go.Scatter(
    x=[0, 1],
    y=[0, 1],
    mode="lines",
    name="Random Classifier",
    line=dict(color="gray", dash="dash")
))

fig_roc.update_layout(
    template="plotly_dark",
    height=450,
    title="Receiver Operating Characteristic",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate",
    xaxis=dict(range=[0, 1]),
    yaxis=dict(range=[0, 1]),
    font=dict(size=13)
)

st.plotly_chart(fig_roc, use_container_width=True)

# Precision-Recall Curve
st.markdown("### 🎯 Precision-Recall Curve")

from sklearn.metrics import precision_recall_curve

pr_precision, pr_recall, pr_thresholds = precision_recall_curve(
    y_test,
    y_proba
)

fig_pr = go.Figure()

fig_pr.add_trace(go.Scatter(
    x=pr_recall,
    y=pr_precision,
    mode="lines",
    name=f"XGBoost (AP = {avg_precision:.3f})",
    line=dict(color="#FF4D9D", width=3),
    fill="tozeroy",
    fillcolor="rgba(255,77,157,0.10)"
))

fig_pr.update_layout(
    template="plotly_dark",
    height=450,
    title="Precision-Recall Curve",
    xaxis_title="Recall",
    yaxis_title="Precision",
    xaxis=dict(range=[0, 1]),
    yaxis=dict(range=[0, 1]),
    font=dict(size=13)
)

st.plotly_chart(fig_pr, use_container_width=True)

st.markdown("## 📈 Sensor Analytics")

if st.session_state.prediction_history:

    sensor_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    # TEMPERATURE MONITORING
    st.markdown("### 🌡️ Temperature Monitoring")

    temperature_fig = go.Figure()

    temperature_fig.add_trace(go.Scatter(
        x=list(range(1, len(sensor_df) + 1)),
        y=sensor_df["Air Temperature [K]"],
        mode="lines+markers",
        name="Air Temperature",
        line=dict(color="#38bdf8", width=3),
        marker=dict(size=8)
    ))

    temperature_fig.add_trace(go.Scatter(
        x=list(range(1, len(sensor_df) + 1)),
        y=sensor_df["Process Temperature [K]"],
        mode="lines+markers",
        name="Process Temperature",
        line=dict(color="#a78bfa", width=3),
        marker=dict(size=8)
    ))

    temperature_fig.update_layout(
        title="Machine Temperature Evolution",
        xaxis_title="Prediction Number",
        yaxis_title="Temperature (K)",
        template="plotly_dark",
        height=380,
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", y=1.12)
    )

    st.plotly_chart(
        temperature_fig,
        use_container_width=True
    )

    # MECHANICAL PARAMETERS
    
    # MECHANICAL PARAMETERS
    st.markdown("### ⚙️ Mechanical Parameters")

    col1, col2 = st.columns(2)

    # Rotational Speed Chart
    with col1:
        speed_fig = go.Figure()

        speed_fig.add_trace(go.Bar(
            x=list(range(1, len(sensor_df) + 1)),
            y=sensor_df["Rotational Speed [rpm]"],
            name="Rotational Speed",
            marker_color="#38bdf8"
        ))

        speed_fig.update_layout(
            title="Rotational Speed Monitoring",
            xaxis_title="Prediction Number",
            yaxis_title="Speed (rpm)",
            template="plotly_dark",
            height=350,
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111c30",
            font=dict(color="#e2e8f0")
        )

        st.plotly_chart(speed_fig, use_container_width=True)

    # Torque Chart
    with col2:
        torque_fig = go.Figure()

        torque_fig.add_trace(go.Scatter(
            x=list(range(1, len(sensor_df) + 1)),
            y=sensor_df["Torque [Nm]"],
            mode="lines+markers",
            name="Torque",
            line=dict(color="#f59e0b", width=3),
            marker=dict(size=8)
        ))

        torque_fig.update_layout(
            title="Torque Monitoring",
            xaxis_title="Prediction Number",
            yaxis_title="Torque (Nm)",
            template="plotly_dark",
            height=350,
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111c30",
            font=dict(color="#e2e8f0")
        )

        st.plotly_chart(torque_fig, use_container_width=True)


    # TOOL WEAR
    
    # TOOL WEAR ANALYSIS
    st.markdown("### 🔩 Tool Wear Analysis")

    wear_fig = go.Figure()

    wear_fig.add_trace(go.Scatter(
        x=list(range(1, len(sensor_df) + 1)),
        y=sensor_df["Tool Wear [min]"],
        mode="lines+markers",
        name="Tool Wear",
        line=dict(color="#f472b6", width=3),
        marker=dict(size=9),
        fill="tozeroy",
        fillcolor="rgba(244, 114, 182, 0.10)"
    ))

    wear_fig.update_layout(
        title="Tool Wear Evolution",
        xaxis_title="Prediction Number",
        yaxis_title="Tool Wear (min)",
        template="plotly_dark",
        height=380,
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30",
        font=dict(color="#e2e8f0")
    )

    st.plotly_chart(
        wear_fig,
        use_container_width=True
    )

else:
    st.info(
        "Run machine predictions to generate sensor analytics."
    )


# ==============================
# EXPLAINABLE AI - FEATURE IMPORTANCE
# ==============================

st.divider()
st.markdown("## 🧠 Explainable AI")
st.markdown("### Global Feature Importance")

feature_names = preprocessor.get_feature_names_out()
importance_values = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)

fig_importance = go.Figure(
    go.Bar(
        x=importance_df["Importance"],
        y=importance_df["Feature"],
        orientation="h",
        marker=dict(
            color=importance_df["Importance"],
            colorscale="Blues"
        ),
        text=importance_df["Importance"].apply(
            lambda x: f"{x:.3f}"
        ),
        textposition="outside"
    )
)

fig_importance.update_layout(
    template="plotly_dark",
    title="XGBoost Feature Importance",
    xaxis_title="Importance Score",
    yaxis_title="Machine Parameters",
    height=450,
    showlegend=False
)

st.plotly_chart(
    fig_importance,
    use_container_width=True
)

# ==========================================
# RISK DISTRIBUTION
# ==========================================

st.divider()
st.markdown("## 🎯 Risk Distribution")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    risk_counts = history_df["Prediction"].value_counts()

    risk_fig = go.Figure(data=[go.Pie(
        labels=risk_counts.index,
        values=risk_counts.values,
        hole=0.65,
        marker=dict(
            colors=["#38bdf8", "#f43f5e"]
        ),
        textinfo="label+percent",
        hovertemplate="%{label}: %{value}<extra></extra>"
    )])

    risk_fig.update_layout(
        title="Machine Prediction Distribution",
        template="plotly_dark",
        height=400,
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        showlegend=True
    )

    st.plotly_chart(
        risk_fig,
        use_container_width=True
    )

else:
    st.info("No prediction data available yet.")

# ==========================================
# PREDICTION HISTORY
# ==========================================

st.divider()
st.markdown("## 📋 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.metric(
        "Total Predictions",
        len(history_df)
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Download history
    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No predictions recorded yet. Analyze a machine to start building your history.")


# ==========================================
# NOTIFICATION CENTER
# ==========================================

st.divider()
st.markdown("## 🔔 Notification Center")

if st.session_state.prediction_history:

    notifications_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    high_alerts = notifications_df[
        notifications_df["Risk Level"] == "HIGH"
    ]

    medium_alerts = notifications_df[
        notifications_df["Risk Level"] == "MEDIUM"
    ]

    total_alerts = len(high_alerts) + len(medium_alerts)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🔴 High Priority",
        len(high_alerts)
    )

    col2.metric(
        "🟠 Medium Priority",
        len(medium_alerts)
    )

    col3.metric(
        "📊 Total Alerts",
        total_alerts
    )

    if not high_alerts.empty:
        st.error(
            f"🚨 {len(high_alerts)} machine(s) require immediate attention."
        )

    elif not medium_alerts.empty:
        st.warning(
            f"⚠️ {len(medium_alerts)} machine(s) require preventive inspection."
        )

    else:
        st.success("All analyzed machines are currently classified as LOW risk.")

else:
    st.info("No notifications available yet.")
# ==========================================
# MAINTENANCE ALERT HISTORY
# ==========================================

st.divider()
st.markdown("## 🚨 Maintenance Alert History")

if st.session_state.prediction_history:

    alerts_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    alerts_df = alerts_df[
        alerts_df["Risk Level"].isin(["HIGH", "MEDIUM"])
    ]

    st.metric(
        "Total Maintenance Alerts",
        len(alerts_df)
    )

    if not alerts_df.empty:

        st.dataframe(
            alerts_df[
                [
                    "Date",
                    "Risk Level",
                    "Failure Probability",
                    "Prediction",
                    "Maintenance Recommendation"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("No maintenance alerts detected.")

else:
    st.info("No prediction history available yet.")