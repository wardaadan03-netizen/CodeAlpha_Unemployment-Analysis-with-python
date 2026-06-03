import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pyrefly: ignore [missing-import]
from src.data_loader import load_and_clean_data
# pyrefly: ignore [missing-import]
from src.risk_analyzer import RiskAnalyzer

st.set_page_config(page_title="Employment Intelligence", page_icon="📊", layout="wide")

@st.cache_data
def load_data():
    return load_and_clean_data('data/Unemployment_in_India.csv')

df = load_data()

# ---------------- SAFETY CHECK ----------------
required_cols = ['Date','Year','Unemployment_Rate','Region','Area','Covid_Period']
missing = [c for c in required_cols if c not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

st.title("🇮🇳 Employment Intelligence Dashboard")
st.markdown("*Real-time unemployment analytics for policy decision-making*")

# ---------------- RISK ANALYSIS ----------------
risk_analyzer = RiskAnalyzer()
risk_data = risk_analyzer.calculate_risk_score(df)

# ---------------- METRICS ----------------
col1, col2, col3, col4 = st.columns(4)

latest = df[df['Date'] == df['Date'].max()]
current_unemp = latest['Unemployment_Rate'].mean() if not latest.empty else 0

with col1:
    st.metric("Current Unemployment", f"{current_unemp:.1f}%")

with col2:
    covid_2020 = df[df['Year'] == 2020]
    peak = covid_2020['Unemployment_Rate'].max() if not covid_2020.empty else 0
    st.metric("Peak COVID", f"{peak:.1f}%", "April 2020")

with col3:
    high_risk = len(risk_data[risk_data['Risk_Category'] == '🔴 Critical Risk'])
    st.metric("Critical Risk States", high_risk)

with col4:
    st.metric("States Covered", df['Region'].nunique())

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📈 Trends", "🎯 State Intelligence", "💡 Policy Insights"])

with tab1:
    trend = df.groupby('Date')['Unemployment_Rate'].mean().reset_index()
    fig = px.line(trend, x='Date', y='Unemployment_Rate', title="National Unemployment Trend")
    st.plotly_chart(fig, use_container_width=True)

    ru_data = df.groupby(['Date', 'Area'])['Unemployment_Rate'].mean().reset_index()
    fig2 = px.line(ru_data, x='Date', y='Unemployment_Rate', color='Area', title="Rural vs Urban")
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    state = st.selectbox("Select State", sorted(df['Region'].unique()))
    state_data = df[df['Region'] == state]

    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(state_data, x='Date', y='Unemployment_Rate', color='Area', title=f"{state} - Trend")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        pre = state_data[state_data['Covid_Period'] == 'Pre-COVID']['Unemployment_Rate'].mean()
        post = state_data[state_data['Covid_Period'] == 'Post-COVID']['Unemployment_Rate'].mean()

        fig = go.Figure(data=[
            go.Bar(name='Pre-COVID', x=['Rate'], y=[pre], marker_color='blue'),
            go.Bar(name='Post-COVID', x=['Rate'], y=[post], marker_color='red')
        ])
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Policy Recommendations")

    st.warning("⚠️ Critical Risk States")
    critical_states = risk_data[risk_data['Risk_Category'] == '🔴 Critical Risk'].index.tolist()

    if critical_states:
        st.write(", ".join(critical_states))
        st.write("**Required Actions:** Emergency employment programs, cash transfers, food security")
    else:
        st.write("None")

    st.info("📋 High Priority Interventions")
    st.write("• Strengthen rural employment guarantee schemes")
    st.write("• Urban livelihood missions for migrant workers")
    st.write("• Real-time unemployment tracking systems")