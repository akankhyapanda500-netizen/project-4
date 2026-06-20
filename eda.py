import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for visuals
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

def generate_synthetic_data(filepath="hr_data.csv", num_records=1000):
    """
    Generates a realistic synthetic HR dataset if the file does not already exist.
    This ensures the script runs successfully immediately.
    """
    if os.path.exists(filepath):
        print(f"[Ingestion] Found existing dataset at '{filepath}'. Loading it...")
        return
        
    print(f"[Ingestion] '{filepath}' not found. Generating realistic synthetic dataset with {num_records} records...")
    np.random.seed(42)
    
    # Categories
    departments = ['Research & Development', 'Sales', 'Human Resources']
    dep_probs = [0.65, 0.30, 0.05]
    
    roles_by_dep = {
        'Research & Development': ['Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Research Director'],
        'Sales': ['Sales Executive', 'Sales Representative', 'Manager'],
        'Human Resources': ['Human Resources', 'Manager']
    }
    
    education_fields = ['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Other', 'Human Resources']
    marital_statuses = ['Single', 'Married', 'Divorced']
    travel_options = ['Travel_Rarely', 'Travel_Frequently', 'Non-Travel']
    
    data = []
    
    for i in range(1, num_records + 1):
        emp_id = f"EMP{i:04d}"
        age = int(np.random.randint(18, 61))
        
        # Determine department and job role
        dept = np.random.choice(departments, p=dep_probs)
        role = np.random.choice(roles_by_dep[dept])
        
        # Monthly income: baseline depending on job role + age modifier
        base_income = {
            'Research Scientist': 3500,
            'Laboratory Technician': 3000,
            'Manufacturing Director': 7500,
            'Healthcare Representative': 7000,
            'Research Director': 12000,
            'Sales Executive': 6000,
            'Sales Representative': 2800,
            'Human Resources': 4000,
            'Manager': 14000
        }[role]
        monthly_income = int(base_income + np.random.randint(-500, 1001) + (age - 18) * 100)
        
        # Job satisfaction: 1 to 4
        job_satisfaction = int(np.random.choice([1, 2, 3, 4], p=[0.1, 0.2, 0.4, 0.3]))
        
        # Overtime
        overtime = np.random.choice(['Yes', 'No'], p=[0.28, 0.72])
        
        # Years at company (bounded by age)
        max_years = max(0, age - 20)
        years_at_company = int(np.random.randint(0, max_years + 1)) if max_years > 0 else 0
        
        distance_from_home = int(np.random.randint(1, 30))
        edu_field = np.random.choice(education_fields)
        marital = np.random.choice(marital_statuses)
        travel = np.random.choice(travel_options, p=[0.70, 0.20, 0.10])
        
        # Calculate attrition probability based on risk factors:
        # OverTime (increases risk), low JobSatisfaction (increases risk), low age (increases risk), low monthly income (increases risk)
        attrition_prob = 0.05
        if overtime == 'Yes':
            attrition_prob += 0.15
        if job_satisfaction == 1:
            attrition_prob += 0.20
        elif job_satisfaction == 2:
            attrition_prob += 0.10
        if age < 30:
            attrition_prob += 0.10
        if monthly_income < 4000:
            attrition_prob += 0.15
            
        attrition_prob = min(0.9, max(0.02, attrition_prob))
        attrition = np.random.choice(['Yes', 'No'], p=[attrition_prob, 1 - attrition_prob])
        
        data.append([
            emp_id, age, attrition, dept, role, monthly_income, job_satisfaction,
            overtime, years_at_company, distance_from_home, edu_field, marital, travel
        ])
        
    columns = [
        'EmployeeID', 'Age', 'Attrition', 'Department', 'JobRole', 'MonthlyIncome', 
        'JobSatisfaction', 'OverTime', 'YearsAtCompany', 'DistanceFromHome', 
        'EducationField', 'MaritalStatus', 'BusinessTravel'
    ]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(filepath, index=False)
    print(f"[Ingestion] Synthetic dataset successfully generated and saved to '{filepath}'")

def run_eda(filepath="hr_data.csv", output_dir="outputs"):
    """
    Performs Exploratory Data Analysis on the HR attrition dataset.
    """
    # Create outputs folder if not exists
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load the CSV file
    print("\n--- Step 1: Loading Data ---")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully. Shape: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 2. Inspect dtypes, null counts, and unique values
    print("\n--- Step 2: Dataset Inspection ---")
    print("\n[DataFrame Info / Data Types & Null Counts]:")
    print(df.info())
    
    print("\n[Null Counts Per Column]:")
    print(df.isnull().sum())
    
    print("\n[Unique Values Per Categorical Column]:")
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col != 'EmployeeID':
            print(f"  - {col}: {df[col].nunique()} unique values: {df[col].unique().tolist()}")
            
    # 3. Compute overall attrition rate
    print("\n--- Step 3: Attrition Rate Computation ---")
    total_employees = len(df)
    attrition_counts = df['Attrition'].value_counts()
    yes_count = attrition_counts.get('Yes', 0)
    overall_attrition_rate = (yes_count / total_employees) * 100
    print(f"Overall Attrition Rate: {overall_attrition_rate:.2f}% ({yes_count} out of {total_employees} employees)")
    
    # 4. NumPy Class Imbalance Ratio (No:Yes)
    print("\n--- Step 4: Class Imbalance Ratio ---")
    no_count = attrition_counts.get('No', 0)
    # Using numpy to calculate ratio
    counts_array = np.array([no_count, yes_count], dtype=float)
    imbalance_ratio = counts_array[0] / counts_array[1] if counts_array[1] > 0 else float('inf')
    print(f"Class counts - No: {no_count}, Yes: {yes_count}")
    print(f"Class Imbalance Ratio (No to Yes): {imbalance_ratio:.2f} : 1")
    
    # 5. Descriptive statistics for numerical features
    print("\n--- Step 5: Descriptive Statistics ---")
    numerical_features = ['Age', 'MonthlyIncome', 'YearsAtCompany']
    stats = df[numerical_features].describe().loc[['mean', '50%', 'std']]
    stats.rename(index={'50%': 'median'}, inplace=True)
    print(stats)
    
    # 6. Matplotlib Plots
    print("\n--- Step 6: Generating Matplotlib Plots ---")
    
    # Chart 1: Attrition count bar chart
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    colors = ['#1f77b4', '#d62728'] # Blue for No, Red for Yes
    bars = ax1.bar(attrition_counts.index, attrition_counts.values, color=colors, edgecolor='black', width=0.6)
    ax1.set_title('Employee Attrition Distribution', fontsize=14, fontweight='bold', pad=15)
    ax1.set_ylabel('Number of Employees', fontsize=12)
    ax1.set_xlabel('Attrition Status', fontsize=12)
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 10, f"{int(yval)}", ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    chart1_path = os.path.join(output_dir, 'attrition_overview.png')
    plt.savefig(chart1_path, dpi=300)
    plt.close()
    print(f"Saved: {chart1_path}")
    
    # Chart 2: Age distribution split by Attrition
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    age_yes = df[df['Attrition'] == 'Yes']['Age']
    age_no = df[df['Attrition'] == 'No']['Age']
    
    ax2.hist([age_no, age_yes], bins=15, label=['Active Employees (No)', 'Attrition (Yes)'], 
             color=['#2ca02c', '#d62728'], alpha=0.8, edgecolor='black', stacked=True)
    ax2.set_title('Age Distribution Stacked by Attrition Status', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Age (Years)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.legend(loc='upper right')
    plt.tight_layout()
    chart2_path = os.path.join(output_dir, 'age_distribution_attrition.png')
    plt.savefig(chart2_path, dpi=300)
    plt.close()
    print(f"Saved: {chart2_path}")
    
    # 7. Seaborn Plots
    print("\n--- Step 7: Generating Seaborn Plots ---")
    
    # Chart 3: Attrition rate by Department (bar chart)
    # Calculate attrition rate per department
    dept_attrition = df.groupby('Department')['Attrition'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    dept_attrition.rename(columns={'Attrition': 'AttritionRate'}, inplace=True)
    dept_attrition = dept_attrition.sort_values(by='AttritionRate', ascending=False)
    
    plt.figure(figsize=(8, 5))
    ax3 = sns.barplot(x='Department', y='AttritionRate', data=dept_attrition, palette='flare', edgecolor='black')
    plt.title('Attrition Rate (%) by Department', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Attrition Rate (%)', fontsize=12)
    plt.xlabel('Department', fontsize=12)
    plt.ylim(0, max(dept_attrition['AttritionRate']) * 1.15)
    
    # Add values on top of bars
    for p in ax3.patches:
        ax3.annotate(f"{p.get_height():.1f}%", 
                     (p.get_x() + p.get_width() / 2., p.get_height()), 
                     ha='center', va='center', 
                     xytext=(0, 8), 
                     textcoords='offset points', 
                     fontweight='bold')
                     
    plt.tight_layout()
    chart3_path = os.path.join(output_dir, 'attrition_by_department.png')
    plt.savefig(chart3_path, dpi=300)
    plt.close()
    print(f"Saved: {chart3_path}")
    
    # 8. Print Clean Summary Table
    print("\n--- Step 8: Clean Summary Report ---")
    
    # Identify top findings
    # 1. Attrition rate comparison by department
    highest_dept = dept_attrition.iloc[0]['Department']
    highest_dept_rate = dept_attrition.iloc[0]['AttritionRate']
    
    # 2. Age finding
    mean_age_yes = df[df['Attrition'] == 'Yes']['Age'].mean()
    mean_age_no = df[df['Attrition'] == 'No']['Age'].mean()
    
    # 3. Monthly income finding
    mean_inc_yes = df[df['Attrition'] == 'Yes']['MonthlyIncome'].mean()
    mean_inc_no = df[df['Attrition'] == 'No']['MonthlyIncome'].mean()
    
    top_finding = (
        f"Employees leaving are on average younger ({mean_age_yes:.1f} vs {mean_age_no:.1f} years old) "
        f"and have lower average monthly income (${mean_inc_yes:,.2f} vs ${mean_inc_no:,.2f}). "
        f"The {highest_dept} department shows the highest attrition rate at {highest_dept_rate:.1f}%."
    )
    
    summary_data = {
        "Metric": [
            "Total Employees Analyzed",
            "Overall Attrition Rate (%)",
            "Class Imbalance Ratio (No:Yes)",
            "Average Employee Age",
            "Average Monthly Income",
            "Average Tenure (Years at Company)",
            "Top Insight"
        ],
        "Value": [
            f"{total_employees}",
            f"{overall_attrition_rate:.2f}%",
            f"{imbalance_ratio:.2f} : 1",
            f"{df['Age'].mean():.1f} years",
            f"${df['MonthlyIncome'].mean():,.2f}",
            f"{df['YearsAtCompany'].mean():.1f} years",
            top_finding
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    
    try:
        print(summary_df.to_markdown(index=False))
    except ImportError:
        # Fallback if tabulate is not installed
        for _, row in summary_df.iterrows():
            metric = row['Metric']
            val = row['Value']
            # Break top insight into readable lines if it's too long
            if metric == "Top Insight":
                print(f"| {metric:<30} | {val} |")
            else:
                print(f"| {metric:<30} | {val:<45} |")
    print("="*80)


if __name__ == "__main__":
    # Path settings
    DATA_FILE = "hr_data.csv"
    OUTPUT_FOLDER = "outputs"
    
    # Ensure data is generated if not exists
    generate_synthetic_data(DATA_FILE)
    
    # Run EDA
    run_eda(DATA_FILE, OUTPUT_FOLDER)
