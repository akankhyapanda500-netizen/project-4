import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# Configuration
REPLACEMENT_COST_INR = 150000

# 1. Page Configuration
st.set_page_config(
    page_title="👥 HR Attrition Risk Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .kpi-container {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to load all data
@st.cache_data
def load_all_data():
    raw_path = "data/hr_data.csv"
    processed_path = "data/processed_hr_data.csv"
    scores_path = "outputs/employee_risk_scores.csv"
    comp_path = "outputs/model_comparison_results.csv"
    
    # Load
    df_raw = pd.read_csv(raw_path) if os.path.exists(raw_path) else pd.DataFrame()
    df_proc = pd.read_csv(processed_path) if os.path.exists(processed_path) else pd.DataFrame()
    df_scores = pd.read_csv(scores_path) if os.path.exists(scores_path) else pd.DataFrame()
    df_comp = pd.read_csv(comp_path) if os.path.exists(comp_path) else pd.DataFrame()
    
    # Join scores with raw demographics
    if not df_scores.empty and not df_raw.empty:
        # Merge on EmployeeID
        df_master = pd.merge(df_scores, df_raw[['EmployeeID', 'Department', 'JobRole', 'Age', 'MonthlyIncome', 'OverTime']], on='EmployeeID', how='left')
    else:
        df_master = df_scores
        
    return df_raw, df_proc, df_scores, df_comp, df_master

df_raw, df_proc, df_scores, df_comp, df_master = load_all_data()

# 2. Compute HR Summary Statistics
overall_attrition = 0.0
if not df_raw.empty and 'Attrition' in df_raw.columns:
    overall_attrition = (df_raw['Attrition'] == 'Yes').mean() * 100

best_model_name = "N/A"
best_model_auc = 0.0
if not df_comp.empty:
    best_row = df_comp.loc[df_comp['ROC-AUC'].idxmax()]
    best_model_name = best_row['Model']
    best_model_auc = best_row['ROC-AUC']

num_high_risk = 0
if not df_scores.empty:
    num_high_risk = len(df_scores[df_scores['risk_tier'] == 'High'])

highest_risk_dept = "N/A"
if not df_master.empty and 'Department' in df_master.columns:
    dept_risk = df_master.groupby('Department')['risk_probability'].mean().reset_index()
    if not dept_risk.empty:
        highest_risk_dept = dept_risk.sort_values(by='risk_probability', ascending=False).iloc[0]['Department']

est_cost = num_high_risk * REPLACEMENT_COST_INR

# 3. Sidebar Filtering
st.sidebar.title("🔍 Filter Controls")
selected_dept = st.sidebar.multiselect("Department", options=df_master['Department'].dropna().unique() if 'Department' in df_master.columns else [])
selected_role = st.sidebar.multiselect("Job Role", options=df_master['JobRole'].dropna().unique() if 'JobRole' in df_master.columns else [])
selected_tier = st.sidebar.multiselect("Risk Tier", options=['High', 'Medium', 'Low'], default=['High', 'Medium', 'Low'])

# Apply filters
df_filtered = df_master.copy()
if selected_dept:
    df_filtered = df_filtered[df_filtered['Department'].isin(selected_dept)]
if selected_role:
    df_filtered = df_filtered[df_filtered['JobRole'].isin(selected_role)]
if selected_tier:
    df_filtered = df_filtered[df_filtered['risk_tier'].isin(selected_tier)]

# Summary dict for export
summary_dict = {
    'Metric': [
        'Overall Attrition Rate (%)',
        'Best Performing Model',
        'Best Model ROC-AUC',
        'Number of High-Risk Employees',
        'Highest-Risk Department',
        'Configurable Replacement Cost (INR)',
        'Estimated Replacement Cost (INR)'
    ],
    'Value': [
        f"{overall_attrition:.2f}%",
        best_model_name,
        f"{best_model_auc:.4f}",
        num_high_risk,
        highest_risk_dept,
        f"₹{REPLACEMENT_COST_INR:,.2f}",
        f"₹{est_cost:,.2f}"
    ]
}
summary_df = pd.DataFrame(summary_dict)

# Sidebar Download Report
st.sidebar.markdown("---")
st.sidebar.title("📥 Reports Export")
csv_data = summary_df.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(
    label="Download HR Summary Report",
    data=csv_data,
    file_name="HR_Attrition_Summary_Report.csv",
    mime="text/csv"
)

# 4. Main Dashboard Header
st.title("👥 HR Attrition Risk Dashboard")
st.markdown("Interactive workforce risk monitoring pipeline powered by Machine Learning predictive scoring.")

# KPI Cards row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Overall Attrition Rate", f"{overall_attrition:.1f}%")
with kpi2:
    st.metric("High-Risk Employees", f"{num_high_risk}")
with kpi3:
    st.metric("Highest-Risk Department", highest_risk_dept)
with kpi4:
    st.metric("Est. Replacement Cost", f"₹{est_cost:,.0f}", help=f"Based on ₹{REPLACEMENT_COST_INR:,} replacement cost per employee")

# Layout Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "⚠️ Attrition Risk Overview", 
    "📊 Model Performance", 
    "🔍 Risk Drivers", 
    "👤 Employee Risk Lookup"
])

# TAB 1: Attrition Risk Overview
with tab1:
    st.subheader("Workforce Attrition Risk Distribution")
    
    col1, col2 = st.columns(2)
    with col1:
        # Pie chart / Donut chart of Risk Tiers
        tier_counts = df_filtered['risk_tier'].value_counts().reset_index()
        tier_counts.columns = ['Risk Tier', 'Employee Count']
        fig_pie = px.pie(
            tier_counts, 
            values='Employee Count', 
            names='Risk Tier', 
            hole=0.4,
            color='Risk Tier',
            color_discrete_map={'High': '#d62728', 'Medium': '#ff7f0e', 'Low': '#2ca02c'},
            title="Distribution of Workforce across Risk Tiers"
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col2:
        # Attrition probability distribution histogram
        fig_hist = px.histogram(
            df_filtered, 
            x='risk_probability',
            nbins=30,
            color_discrete_sequence=['#d62728'],
            labels={'risk_probability': 'Resignation Risk Probability (0-1)'},
            title="Histogram of Employee Resignation Risk Scores"
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        
    # Department breakdown
    if 'Department' in df_filtered.columns:
        st.subheader("Average Risk Probability by Department")
        dept_avg_risk = df_filtered.groupby('Department')['risk_probability'].mean().reset_index()
        fig_dept = px.bar(
            dept_avg_risk.sort_values(by='risk_probability', ascending=False),
            x='Department',
            y='risk_probability',
            labels={'risk_probability': 'Avg Risk Probability'},
            color='risk_probability',
            color_continuous_scale='Reds',
            title="Department-level Resignation Risk Scores"
        )
        st.plotly_chart(fig_dept, use_container_width=True)

# TAB 2: Model Performance
with tab2:
    st.subheader("Predictive Models Comparison")
    
    if not df_comp.empty:
        st.dataframe(df_comp.style.highlight_max(axis=0, subset=['ROC-AUC', 'F1']), use_container_width=True)
    else:
        st.info("Model comparison results not available.")
        
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.subheader("Confusion Matrix")
        if os.path.exists("outputs/confusion_matrix.png"):
            st.image("outputs/confusion_matrix.png", use_container_width=True)
        else:
            st.info("Confusion matrix plot not found at `outputs/confusion_matrix.png`.")
            
    with col_img2:
        st.subheader("ROC Curve")
        if os.path.exists("outputs/roc_curve.png"):
            st.image("outputs/roc_curve.png", use_container_width=True)
        else:
            st.info("ROC curve plot not found at `outputs/roc_curve.png`.")

# TAB 3: Risk Drivers
with tab3:
    st.subheader("Top Predictive Drivers of Attrition")
    
    if os.path.exists("outputs/feature_importance.png"):
        st.image("outputs/feature_importance.png", use_container_width=True)
    else:
        st.info("Feature importance plot not found at `outputs/feature_importance.png`.")
        
    st.subheader("Key Attrition Correlates")
    col_dr1, col_dr2 = st.columns(2)
    with col_dr1:
        if os.path.exists("outputs/income_vs_attrition_boxplot.png"):
            st.image("outputs/income_vs_attrition_boxplot.png", use_container_width=True)
        else:
            st.info("MonthlyIncome boxplot not found.")
    with col_dr2:
        if os.path.exists("outputs/satisfaction_vs_attrition_boxplot.png"):
            st.image("outputs/satisfaction_vs_attrition_boxplot.png", use_container_width=True)
        else:
            st.info("satisfaction_index boxplot not found.")

# TAB 4: Employee Risk Lookup
with tab4:
    st.subheader("Workforce Attrition Risk Profiles")
    st.markdown("Search or filter employee risk records. Columns are sortable.")
    
    search_query = st.text_input("🔍 Search by EmployeeID:", "")
    
    df_lookup = df_filtered.copy()
    if search_query:
        df_lookup = df_lookup[df_lookup['EmployeeID'].astype(str).str.contains(search_query, case=False)]
        
    # Re-order columns for display
    display_cols = ['EmployeeID', 'risk_probability', 'risk_tier', 'Department', 'JobRole', 'Age', 'MonthlyIncome', 'OverTime']
    existing_disp_cols = [c for c in display_cols if c in df_lookup.columns]
    
    st.dataframe(
        df_lookup[existing_disp_cols].sort_values(by='risk_probability', ascending=False),
        use_container_width=True,
        hide_index=True
    )
