import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from aqua_ml_pipeline import InferenceEngine, AquaDataProcessor
import os
from datetime import datetime

# Page Configuration
st.set_page_config(
    page_title="AquaOS | Water Intelligence Command Center",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .stAlert {
        border-radius: 10px;
    }
    h1, h2, h3 {
        color: #1e3d59;
        font-family: 'Inter', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

# Helper to Load Data & Model
@st.cache_resource
def load_resources():
    if not os.path.exists('models/aqua_model.joblib'):
        return None, None, None
    
    engine = InferenceEngine('models/aqua_model.joblib', 'models/aqua_processor.joblib')
    df = pd.read_excel('AquaOS_large_dataset.xlsx')
    return engine, df

engine, df = load_resources()

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/water.png", width=80)
st.sidebar.title("AquaOS Control")
menu = st.sidebar.radio("Navigation", ["Dashboard", "Predictive Sandbox", "Alert Logs"])

if engine is None:
    st.error("Model artifacts not found! Please run 'python run_pipeline.py' first.")
    st.stop()

# --- DASHBOARD PAGE ---
if menu == "Dashboard":
    st.title("💧 AquaOS Water Intelligence")
    st.markdown("### System-Wide Health Monitoring")
    
    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Active Zones", df['zone_id'].nunique())
    with col2:
        leaks = df[df['anomaly_type'] == 'leak'].shape[0]
        st.metric("Total Leaks Detected", leaks, delta=f"{leaks} in period", delta_color="inverse")
    with col3:
        avg_deficit = df['deficit_pct'].mean()
        st.metric("Avg Deficit %", f"{avg_deficit:.1f}%")
    with col4:
        st.metric("System Status", "Operational", delta_color="normal")

    st.divider()

    # Visualizations
    row2_col1, row2_col2 = st.columns([2, 1])
    
    with row2_col1:
        st.subheader("Anomaly Distribution by Zone")
        fig_bar = px.histogram(df, x="zone_name", color="anomaly_type", barmode="group",
                             color_discrete_sequence=px.colors.qualitative.Safe)
        fig_bar.update_layout(plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)

    with row2_col2:
        st.subheader("Current Risk Profile")
        fig_pie = px.pie(df, names="anomaly_type", hole=0.4,
                        color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Live Network Data Sample")
    st.dataframe(df.head(10), use_container_width=True)

# --- PREDICTIVE SANDBOX ---
elif menu == "Predictive Sandbox":
    st.title("🧪 Predictive Sandbox")
    st.markdown("Manually input sensor data to simulate an event and test the ML model.")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            zone_id = st.selectbox("Zone ID", df['zone_id'].unique())
            inlet = st.number_input("Inlet Flow (L/s)", min_value=0, value=2500)
            outlet = st.number_input("Outlet Flow (L/s)", min_value=0, value=2000)
            p_in = st.number_input("Pressure In (PSI)", min_value=0, value=65)
            
        with col2:
            p_out = st.number_input("Pressure Out (PSI)", min_value=0, value=60)
            population = st.number_input("Population", min_value=0, value=15000)
            demand = population * 135
            supply = outlet
            deficit = ((demand - supply) / demand) * 100
            st.info(f"Calculated Deficit: {deficit:.2f}%")

        submit = st.form_submit_submit = st.form_submit_button("Predict Anomaly Status")

    if submit:
        # Prepare data for model
        input_data = {
            'timestamp': datetime.now(),
            'zone_id': zone_id,
            'inlet': inlet,
            'outlet': outlet,
            'pressure_in': p_in,
            'pressure_out': p_out,
            'population': population,
            'demand': demand,
            'supply': supply,
            'deficit_pct': deficit
        }
        
        prediction = engine.predict(input_data)[0]
        
        st.divider()
        if prediction == 'normal':
            st.success(f"### Predicted Status: {prediction.upper()}")
            st.balloons()
        elif prediction == 'leak':
            st.error(f"### ALERT: {prediction.upper()} DETECTED")
            st.warning("Immediate inspection required in Zone " + zone_id)
        else:
            st.warning(f"### STATUS: {prediction.upper()}")

# --- ALERT LOGS ---
elif menu == "Alert Logs":
    st.title("📋 Historical Alert Logs")
    # In a real app, this would read from a database or a file
    # For now, we show the anomalies from the dataset
    alert_df = df[df['anomaly_type'] != 'normal'].copy()
    alert_df = alert_df.sort_values(by='timestamp', ascending=False)
    
    st.dataframe(alert_df[['timestamp', 'zone_name', 'anomaly_type', 'deficit_pct']], 
                 use_container_width=True)
