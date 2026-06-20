import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

def run_attrition_drivers_analysis(raw_path="data/hr_data.csv", processed_path="data/processed_hr_data.csv", output_dir="outputs"):
    """
    Performs Phase 3: Exploratory Analysis of Attrition Drivers.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if files exist
    if not os.path.exists(raw_path) or not os.path.exists(processed_path):
        raise FileNotFoundError(f"Ensure both raw '{raw_path}' and processed '{processed_path}' datasets exist.")
        
    print(f"[Loading Data] Loading raw data from '{raw_path}' and processed data from '{processed_path}'...")
    df_raw = pd.read_csv(raw_path)
    df_proc = pd.read_csv(processed_path)
    
    # Step 1: Compute and print attrition rate (%) grouped by categorical factors
    print("\n" + "="*80)
    print("                      GROUPED ATTRITION RATE (%) REPORT")
    print("="*80)
    
    group_cols = ['JobRole', 'Department', 'OverTime', 'MaritalStatus', 'BusinessTravel']
    for col in group_cols:
        if col in df_raw.columns:
            # Handle possible nulls in raw by dropping them
            df_temp = df_raw.dropna(subset=[col, 'Attrition'])
            grouped = df_temp.groupby(col)['Attrition'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
            grouped.rename(columns={'Attrition': 'AttritionRate (%)'}, inplace=True)
            grouped = grouped.sort_values(by='AttritionRate (%)', ascending=False)
            try:
                print(grouped.to_markdown(index=False))
            except ImportError:
                # Fallback if tabulate is missing
                print(f"| {col:<25} | AttritionRate (%) |")
                print(f"|{'-'*27}|{'-'*20}|")
                for _, row in grouped.iterrows():
                    val_col = row[col]
                    val_rate = row['AttritionRate (%)']
                    print(f"| {str(val_col):<25} | {val_rate:<17.2f}% |")
            print("-" * 50)

            
    # Step 2: Use Seaborn to plot
    print("\n[Plotting] Generating boxplots and bar charts...")
    
    # 2.1 Attrition rate by JobRole (horizontal bar chart, sorted descending)
    # Using df_raw for readable labels
    jobrole_attrition = df_raw.groupby('JobRole')['Attrition'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    jobrole_attrition.rename(columns={'Attrition': 'AttritionRate'}, inplace=True)
    jobrole_attrition = jobrole_attrition.sort_values(by='AttritionRate', ascending=True) # Ascending for horizontal bar
    
    plt.figure(figsize=(12, 6))
    ax1 = sns.barplot(x='AttritionRate', y='JobRole', data=jobrole_attrition, palette='Reds_d', edgecolor='black')
    plt.title('Attrition Rate (%) by Job Role', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Attrition Rate (%)', fontsize=12)
    plt.ylabel('Job Role', fontsize=12)
    
    # Annotate bar values
    for p in ax1.patches:
        width = p.get_width()
        ax1.text(width + 0.5, p.get_y() + p.get_height()/2., f'{width:.1f}%', 
                 ha="left", va="center", fontweight='bold')
                 
    plt.tight_layout()
    chart1_path = os.path.join(output_dir, 'attrition_by_jobrole.png')
    plt.savefig(chart1_path, dpi=300)
    plt.close()
    print(f"Saved: {chart1_path}")
    
    # Since processed data is scaled, boxplots of MonthlyIncome and satisfaction_index are scaled.
    # To keep charts interpretable, we use unscaled columns but map to AttritionFlag (Yes vs No) from processed/raw data.
    # Let's map df_raw['Attrition'] to df_raw['AttritionFlag'] or just plot df_raw
    df_raw_plot = df_raw.copy()
    if 'AttritionFlag' not in df_raw_plot.columns:
        df_raw_plot['AttritionFlag'] = df_raw_plot['Attrition'].apply(lambda x: 'Yes (Left)' if str(x).strip().lower() == 'yes' else 'No (Stayed)')
        
    # satisfaction_index is calculated in df_proc, let's copy satisfaction_index to df_raw_plot
    if 'satisfaction_index' in df_proc.columns:
        # In df_proc it is scaled. Let's compute it unscaled from raw data
        sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction']
        existing_sat_cols = [col for col in sat_cols if col in df_raw_plot.columns]
        if len(existing_sat_cols) > 0:
            df_raw_plot['satisfaction_index'] = df_raw_plot[existing_sat_cols].mean(axis=1)
            
    # 2.2 MonthlyIncome vs AttritionFlag (boxplot)
    plt.figure(figsize=(12, 6))
    # Red for Yes, Green for No
    sns.boxplot(x='AttritionFlag', y='MonthlyIncome', data=df_raw_plot, palette={'Yes (Left)': '#d62728', 'No (Stayed)': '#2ca02c'})
    plt.title('Monthly Income Distribution by Attrition Status', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Attrition Status', fontsize=12)
    plt.ylabel('Monthly Income ($)', fontsize=12)
    plt.tight_layout()
    chart2_path = os.path.join(output_dir, 'income_vs_attrition_boxplot.png')
    plt.savefig(chart2_path, dpi=300)
    plt.close()
    print(f"Saved: {chart2_path}")
    
    # 2.3 satisfaction_index vs AttritionFlag (boxplot)
    if 'satisfaction_index' in df_raw_plot.columns:
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='AttritionFlag', y='satisfaction_index', data=df_raw_plot, palette={'Yes (Left)': '#d62728', 'No (Stayed)': '#2ca02c'})
        plt.title('Satisfaction Index Distribution by Attrition Status', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Attrition Status', fontsize=12)
        plt.ylabel('Satisfaction Index (Average of Job, Env, Rel Satisfaction)', fontsize=12)
        plt.tight_layout()
        chart3_path = os.path.join(output_dir, 'satisfaction_vs_attrition_boxplot.png')
        plt.savefig(chart3_path, dpi=300)
        plt.close()
        print(f"Saved: {chart3_path}")
        
    # Step 3: Compute Pearson correlation of all numeric features against AttritionFlag
    print("\n[Correlation] Analyzing top 5 strongest correlation features against AttritionFlag...")
    correlations = df_proc.corr()['AttritionFlag'].drop('AttritionFlag')
    # Take absolute values to find strongest relationship magnitude, sort descending
    top5_corr_indices = correlations.abs().sort_values(ascending=False).head(5).index
    top5_correlations = correlations[top5_corr_indices].sort_values(ascending=True) # Ascending for horizontal plotting
    
    plt.figure(figsize=(12, 6))
    # Map colors based on direction of correlation
    colors = ['#d62728' if x > 0 else '#2ca02c' for x in top5_correlations.values]
    ax4 = sns.barplot(x=top5_correlations.values, y=top5_correlations.index, palette=colors, edgecolor='black')
    plt.title('Top 5 Strongest Risk Factors / Correlates of Attrition', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Pearson Correlation Coefficient', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    
    # Add correlation values
    for p in ax4.patches:
        width = p.get_width()
        align = "left" if width > 0 else "right"
        offset = 0.01 if width > 0 else -0.01
        ax4.text(width + offset, p.get_y() + p.get_height()/2., f'{width:.3f}', 
                 ha=align, va="center", fontweight='bold')
                 
    plt.axvline(0, color='black', linewidth=0.8, linestyle='--')
    plt.tight_layout()
    chart4_path = os.path.join(output_dir, 'top5_risk_factors.png')
    plt.savefig(chart4_path, dpi=300)
    plt.close()
    print(f"Saved: {chart4_path}")
    
    # Step 4: Create a cross-tabulation of tenure_band x Department showing attrition rate (%)
    print("\n[Cross-tabulation] Generating tenure_band x Department attrition heatmap...")
    
    # Map tenure_band
    def get_tenure_band(years):
        if years <= 2:
            return '0-2'
        elif years <= 5:
            return '3-5'
        elif years <= 10:
            return '6-10'
        else:
            return '10+'
            
    df_raw_plot['tenure_band'] = df_raw_plot['YearsAtCompany'].apply(get_tenure_band)
    
    # Pivot table/crosstab of tenure_band x Department showing Attrition %
    crosstab_df = df_raw_plot.pivot_table(
        index='tenure_band', 
        columns='Department', 
        values='Attrition', 
        aggfunc=lambda x: (x == 'Yes').mean() * 100
    )
    # Reindex tenure_band index to order properly
    crosstab_df = crosstab_df.reindex(['0-2', '3-5', '6-10', '10+'])
    
    plt.figure(figsize=(12, 6))
    sns.heatmap(crosstab_df, annot=True, fmt=".1f", cmap="Reds", linewidths=0.5, cbar_kws={'label': 'Attrition Rate (%)'})
    plt.title('Attrition Rate (%) Heatmap by Tenure Band and Department', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Department', fontsize=12)
    plt.ylabel('Tenure Band (Years at Company)', fontsize=12)
    plt.tight_layout()
    chart5_path = os.path.join(output_dir, 'tenure_department_crosstab_heatmap.png')
    plt.savefig(chart5_path, dpi=300)
    plt.close()
    print(f"Saved: {chart5_path}")
    
    # Step 5: Print written summary of 3 findings
    print("\n" + "="*80)
    print("                         SUMMARY OF KEY FINDINGS")
    print("="*80)
    
    # Calculation for overtime ratio
    ot_attrition = df_raw.groupby('OverTime')['Attrition'].apply(lambda x: (x == 'Yes').mean() * 100)
    ot_ratio = ot_attrition.get('Yes', 0) / ot_attrition.get('No', 1)
    
    # Job satisfaction rating
    low_sat_attrition = df_raw_plot[df_raw_plot['satisfaction_index'] < 2.5]['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0).mean() * 100
    high_sat_attrition = df_raw_plot[df_raw_plot['satisfaction_index'] >= 2.5]['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0).mean() * 100
    sat_ratio = low_sat_attrition / high_sat_attrition if high_sat_attrition > 0 else 0
    
    # Age or Monthly income ratio
    mean_income_yes = df_raw_plot[df_raw_plot['AttritionFlag'] == 'Yes (Left)']['MonthlyIncome'].mean()
    mean_income_no = df_raw_plot[df_raw_plot['AttritionFlag'] == 'No (Stayed)']['MonthlyIncome'].mean()
    income_diff_pct = ((mean_income_no - mean_income_yes) / mean_income_no) * 100
    
    print(f"1. Overtime is the strongest single predictor of attrition: Employees working OverTime=Yes have an attrition rate of {ot_attrition.get('Yes', 0):.1f}% vs {ot_attrition.get('No', 0):.1f}% for OverTime=No ({ot_ratio:.1f}x higher attrition risk).")
    print(f"2. Low overall satisfaction remains a high risk factor: Employees with a satisfaction index below 2.5 experience {low_sat_attrition:.1f}% attrition compared to {high_sat_attrition:.1f}% for satisfied employees ({sat_ratio:.1f}x higher attrition risk).")
    print(f"3. Lower base pay correlates with higher attrition: Employees who left had an average monthly income of ${mean_income_yes:,.2f}, which is {income_diff_pct:.1f}% lower than those who stayed (${mean_income_no:,.2f}).")
    print("="*80)

if __name__ == "__main__":
    run_attrition_drivers_analysis()
