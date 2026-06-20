import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

def generate_phase2_synthetic_data(filepath="data/hr_data.csv", num_records=1000):
    """
    Generates a realistic synthetic HR dataset containing all required columns
    for Phase 2 if the file does not already exist.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        print(f"[Ingestion] Found existing dataset at '{filepath}'")
        return
        
    print(f"[Ingestion] Generating synthetic dataset at '{filepath}' with {num_records} records...")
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
        
        # Job Level: 1 to 5
        if 'Manager' in role or 'Director' in role:
            job_level = int(np.random.choice([4, 5], p=[0.6, 0.4]))
        elif 'Representative' in role:
            job_level = int(np.random.choice([2, 3], p=[0.7, 0.3]))
        else:
            job_level = int(np.random.choice([1, 2], p=[0.8, 0.2]))
            
        # Monthly income: baseline depending on job level
        monthly_income = int(job_level * 3000 + np.random.randint(-1000, 1001) + (age - 18) * 50)
        monthly_income = max(1000, monthly_income)
        
        # Satisfaction scores: 1 to 4
        job_sat = int(np.random.choice([1, 2, 3, 4], p=[0.1, 0.2, 0.4, 0.3]))
        env_sat = int(np.random.choice([1, 2, 3, 4], p=[0.12, 0.18, 0.4, 0.3]))
        rel_sat = int(np.random.choice([1, 2, 3, 4], p=[0.08, 0.22, 0.4, 0.3]))
        
        # Overtime
        overtime = np.random.choice(['Yes', 'No'], p=[0.28, 0.72])
        
        # Years at company (bounded by age)
        max_years = max(0, age - 20)
        years_at_company = int(np.random.randint(0, max_years + 1)) if max_years > 0 else 0
        
        distance_from_home = int(np.random.randint(1, 30))
        edu_field = np.random.choice(education_fields)
        marital = np.random.choice(marital_statuses)
        travel = np.random.choice(travel_options, p=[0.70, 0.20, 0.10])
        
        # Calculate attrition probability based on risk factors
        attrition_prob = 0.05
        if overtime == 'Yes':
            attrition_prob += 0.15
        if job_sat == 1:
            attrition_prob += 0.15
        if env_sat == 1:
            attrition_prob += 0.10
        if age < 30:
            attrition_prob += 0.10
        if monthly_income < 4000:
            attrition_prob += 0.15
            
        attrition_prob = min(0.9, max(0.02, attrition_prob))
        attrition = np.random.choice(['Yes', 'No'], p=[attrition_prob, 1 - attrition_prob])
        
        # Non-predictive constant columns
        emp_count = 1
        std_hours = 80
        over_18 = 'Y'
        emp_num = i
        
        # Introduce a few random null values to demonstrate null handling
        if i % 100 == 0:
            age = np.nan
        if i % 150 == 0:
            dept = np.nan
            
        data.append([
            emp_id, emp_num, age, attrition, dept, role, monthly_income, job_sat,
            env_sat, rel_sat, overtime, years_at_company, distance_from_home,
            job_level, marital, travel, edu_field, emp_count, std_hours, over_18
        ])
        
    columns = [
        'EmployeeID', 'EmployeeNumber', 'Age', 'Attrition', 'Department', 'JobRole', 'MonthlyIncome', 
        'JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction', 'OverTime', 
        'YearsAtCompany', 'DistanceFromHome', 'JobLevel', 'MaritalStatus', 'BusinessTravel', 
        'EducationField', 'EmployeeCount', 'StandardHours', 'Over18'
    ]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(filepath, index=False)
    print(f"[Ingestion] Synthetic dataset successfully generated and saved to '{filepath}'")

def drop_irrelevant_columns(df):
    """
    Drops non-predictive columns.
    """
    cols_to_drop = ['EmployeeID', 'EmployeeNumber', 'EmployeeCount', 'StandardHours', 'Over18']
    existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    
    df_dropped = df.drop(columns=existing_cols_to_drop)
    print(f"[Drop Columns] Dropped non-predictive columns: {existing_cols_to_drop}")
    return df_dropped

def handle_nulls(df):
    """
    Imputes missing values: median for numeric, mode for categorical.
    """
    df_imputed = df.copy()
    
    # Identify numeric and categorical columns
    numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns
    categorical_cols = df_imputed.select_dtypes(include=['object', 'category']).columns
    
    # Handle numeric nulls
    numeric_nulls = df_imputed[numeric_cols].isnull().sum()
    imputed_numeric = []
    for col in numeric_cols:
        if df_imputed[col].isnull().any():
            median_val = df_imputed[col].median()
            df_imputed[col] = df_imputed[col].fillna(median_val)
            imputed_numeric.append(col)
            
    # Handle categorical nulls
    categorical_nulls = df_imputed[categorical_cols].isnull().sum()
    imputed_categorical = []
    for col in categorical_cols:
        if df_imputed[col].isnull().any():
            mode_val = df_imputed[col].mode()[0]
            df_imputed[col] = df_imputed[col].fillna(mode_val)
            imputed_categorical.append(col)
            
    print(f"[Null Imputation] Imputed numeric columns (with median): {imputed_numeric}")
    print(f"[Null Imputation] Imputed categorical columns (with mode): {imputed_categorical}")
    return df_imputed

def encode_categoricals(df):
    """
    Encodes the Attrition target and other categorical columns.
    """
    df_encoded = df.copy()
    
    # Encode target Attrition -> AttritionFlag
    if 'Attrition' in df_encoded.columns:
        df_encoded['AttritionFlag'] = df_encoded['Attrition'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
        df_encoded = df_encoded.drop(columns=['Attrition'])
        print("[Categorical Encoding] Encoded target 'Attrition' to 'AttritionFlag'")
        
    # Label encode categorical variables
    cols_to_label_encode = ['Department', 'JobRole', 'MaritalStatus', 'BusinessTravel', 'EducationField', 'OverTime']
    
    label_encoders = {}
    for col in cols_to_label_encode:
        if col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            label_encoders[col] = le
            print(f"[Categorical Encoding] Label encoded column: '{col}'")
            
    return df_encoded

def create_derived_features(df):
    """
    Creates derived features.
    """
    df_derived = df.copy()
    
    # 1. tenure_band: bucket YearsAtCompany
    def get_tenure_band(years):
        if years <= 2:
            return '0-2'
        elif years <= 5:
            return '3-5'
        elif years <= 10:
            return '6-10'
        else:
            return '10+'
            
    if 'YearsAtCompany' in df_derived.columns:
        df_derived['tenure_band'] = df_derived['YearsAtCompany'].apply(get_tenure_band)
        # Convert tenure_band to numeric codes (Label encode for scaling/correlation)
        le = LabelEncoder()
        df_derived['tenure_band'] = le.fit_transform(df_derived['tenure_band'])
        print("[Derived Features] Created and label encoded 'tenure_band'")
        
    # 2. satisfaction_index: mean of JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction
    sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction']
    existing_sat_cols = [col for col in sat_cols if col in df_derived.columns]
    if len(existing_sat_cols) > 0:
        df_derived['satisfaction_index'] = df_derived[existing_sat_cols].mean(axis=1)
        print(f"[Derived Features] Created 'satisfaction_index' from {existing_sat_cols}")
        
    # 3. income_per_joblevel: MonthlyIncome / JobLevel
    if 'MonthlyIncome' in df_derived.columns and 'JobLevel' in df_derived.columns:
        # Avoid division by zero
        df_derived['income_per_joblevel'] = df_derived['MonthlyIncome'] / df_derived['JobLevel'].replace(0, 1)
        print("[Derived Features] Created 'income_per_joblevel'")
        
    # 4. overtime_flag: 1 if OverTime == "Yes" or label encoded OverTime == 1 (assuming 1 is Yes)
    # Since we label encoded OverTime, we can map/check or derive from raw.
    # To be safe, if 'OverTime' is already encoded, we define overtime_flag as 'OverTime'.
    # If the user wants 1 if OverTime == "Yes" else 0:
    if 'OverTime' in df_derived.columns:
        df_derived['overtime_flag'] = df_derived['OverTime']
        print("[Derived Features] Created 'overtime_flag'")
        
    return df_derived

def scale_features(df):
    """
    Applies StandardScaler to all numeric feature columns (excluding target AttritionFlag)
    """
    df_scaled = df.copy()
    
    # Identify feature columns to scale (all numeric except AttritionFlag)
    cols_to_scale = df_scaled.select_dtypes(include=[np.number]).columns.tolist()
    if 'AttritionFlag' in cols_to_scale:
        cols_to_scale.remove('AttritionFlag')
        
    scaler = StandardScaler()
    df_scaled[cols_to_scale] = scaler.fit_transform(df_scaled[cols_to_scale])
    print(f"[Feature Scaling] Applied StandardScaler to numeric features: {cols_to_scale}")
    return df_scaled

def main():
    input_path = "data/hr_data.csv"
    output_path = "data/processed_hr_data.csv"
    heatmap_path = "outputs/feature_correlation_heatmap.png"
    
    # Ensure inputs/outputs dirs exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    
    # Helper to generate dataset if missing
    generate_phase2_synthetic_data(input_path)
    
    # Ingestion
    print(f"\n[Ingestion] Loading raw data from '{input_path}'...")
    df = pd.read_csv(input_path)
    
    # Feature Engineering Pipeline
    df_processed = drop_irrelevant_columns(df)
    df_processed = handle_nulls(df_processed)
    df_processed = encode_categoricals(df_processed)
    df_processed = create_derived_features(df_processed)
    df_processed = scale_features(df_processed)
    
    # Save the processed data
    df_processed.to_csv(output_path, index=False)
    print(f"[Export] Saved processed dataset to '{output_path}'")
    
    # Plot Correlation Heatmap
    if 'AttritionFlag' in df_processed.columns:
        plt.figure(figsize=(12, 10))
        # Compute correlations
        correlations = df_processed.corr()
        
        # Sort features by correlation with AttritionFlag
        attrition_corr = correlations[['AttritionFlag']].sort_values(by='AttritionFlag', ascending=False)
        
        # Plot heatmap
        sns.heatmap(correlations, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
        plt.title("Correlation Heatmap of Engineered Features & AttritionFlag", fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig(heatmap_path, dpi=300)
        plt.close()
        print(f"[Plotting] Saved correlation heatmap to '{heatmap_path}'")
        
    print(f"\n[SUCCESS] Feature engineering complete. Shape: {df_processed.shape}")

if __name__ == "__main__":
    main()
