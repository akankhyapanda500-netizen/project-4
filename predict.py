import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_preprocessors_and_model(model_path="models/best_attrition_model.pkl", raw_data_path="data/hr_data.csv"):
    """
    Loads the trained model and fits the encoders and scaler on the base data.
    This guarantees that new inference samples are preprocessed exactly like the training data.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at '{model_path}'. Run Phase 4 training first.")
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"Reference raw dataset not found at '{raw_data_path}'.")
        
    model = joblib.load(model_path)
    df_ref = pd.read_csv(raw_data_path)
    
    # Re-run drop columns on reference to get matching columns
    cols_to_drop = ['EmployeeID', 'EmployeeNumber', 'EmployeeCount', 'StandardHours', 'Over18']
    existing_cols = [c for c in cols_to_drop if c in df_ref.columns]
    df_ref = df_ref.drop(columns=existing_cols)
    
    # Fill nulls
    numeric_cols = df_ref.select_dtypes(include=[np.number]).columns
    categorical_cols = df_ref.select_dtypes(include=['object', 'category']).columns
    
    medians = {}
    modes = {}
    for col in numeric_cols:
        medians[col] = df_ref[col].median()
        df_ref[col] = df_ref[col].fillna(medians[col])
    for col in categorical_cols:
        modes[col] = df_ref[col].mode()[0]
        df_ref[col] = df_ref[col].fillna(modes[col])
        
    # Encoders
    label_encoders = {}
    cols_to_label_encode = ['Department', 'JobRole', 'MaritalStatus', 'BusinessTravel', 'EducationField', 'OverTime']
    for col in cols_to_label_encode:
        if col in df_ref.columns:
            le = LabelEncoder()
            df_ref[col] = le.fit_transform(df_ref[col].astype(str))
            label_encoders[col] = le
            
    # Target
    if 'Attrition' in df_ref.columns:
        df_ref = df_ref.drop(columns=['Attrition'])
        
    # Derived Features
    def get_tenure_band(years):
        if years <= 2:
            return '0-2'
        elif years <= 5:
            return '3-5'
        elif years <= 10:
            return '6-10'
        else:
            return '10+'
            
    if 'YearsAtCompany' in df_ref.columns:
        df_ref['tenure_band'] = df_ref['YearsAtCompany'].apply(get_tenure_band)
        le = LabelEncoder()
        df_ref['tenure_band'] = le.fit_transform(df_ref['tenure_band'])
        label_encoders['tenure_band'] = le
        
    sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction']
    existing_sat_cols = [col for col in sat_cols if col in df_ref.columns]
    if len(existing_sat_cols) > 0:
        df_ref['satisfaction_index'] = df_ref[existing_sat_cols].mean(axis=1)
        
    if 'MonthlyIncome' in df_ref.columns and 'JobLevel' in df_ref.columns:
        df_ref['income_per_joblevel'] = df_ref['MonthlyIncome'] / df_ref['JobLevel'].replace(0, 1)
        
    if 'OverTime' in df_ref.columns:
        df_ref['overtime_flag'] = df_ref['OverTime']
        
    # Scaler
    scaler = StandardScaler()
    cols_to_scale = df_ref.select_dtypes(include=[np.number]).columns.tolist()
    scaler.fit(df_ref[cols_to_scale])
    
    return model, label_encoders, scaler, medians, modes, cols_to_scale

def preprocess_single_sample(sample_dict, label_encoders, scaler, medians, modes, cols_to_scale):
    """
    Applies the preprocessing pipeline to a single input dictionary.
    """
    df = pd.DataFrame([sample_dict])
    
    # Handle missing values
    for col, median_val in medians.items():
        if col not in df.columns:
            df[col] = median_val
        else:
            df[col] = df[col].fillna(median_val)
            
    for col, mode_val in modes.items():
        if col not in df.columns:
            df[col] = mode_val
        else:
            df[col] = df[col].fillna(mode_val)
            
    # Derived Features
    def get_tenure_band(years):
        if years <= 2:
            return '0-2'
        elif years <= 5:
            return '3-5'
        elif years <= 10:
            return '6-10'
        else:
            return '10+'
            
    df['tenure_band'] = df['YearsAtCompany'].apply(get_tenure_band)
    
    sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction']
    df['satisfaction_index'] = df[sat_cols].mean(axis=1)
    df['income_per_joblevel'] = df['MonthlyIncome'] / df['JobLevel'].replace(0, 1)
    df['overtime_flag'] = df['OverTime'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    
    # Label encode
    cols_to_label_encode = ['Department', 'JobRole', 'MaritalStatus', 'BusinessTravel', 'EducationField', 'OverTime', 'tenure_band']
    for col in cols_to_label_encode:
        le = label_encoders[col]
        # Handle unseen labels by mapping to default if needed
        val = str(df[col].iloc[0])
        if val not in le.classes_:
            df[col] = le.transform([le.classes_[0]])[0]
        else:
            df[col] = le.transform([val])[0]
            
    # Select feature columns in correct order
    df_features = df[cols_to_scale]
    
    # Scale
    df_features_scaled = pd.DataFrame(
        scaler.transform(df_features), 
        columns=cols_to_scale
    )
    
    return df_features_scaled

def main():
    try:
        model, label_encoders, scaler, medians, modes, cols_to_scale = load_preprocessors_and_model()
    except Exception as e:
        print(f"Error: {e}")
        return
        
    print("\n--- Phase 5: Model Inference CLI ---")
    print("Preprocessors and trained model loaded successfully.")
    
    # Test sample with high attrition risk:
    # Younger, Single, works Overtime, lower satisfaction, lower monthly income
    high_risk_sample = {
        'Age': 24,
        'Department': 'Sales',
        'JobRole': 'Sales Representative',
        'MonthlyIncome': 2500,
        'JobSatisfaction': 1,
        'EnvironmentSatisfaction': 1,
        'RelationshipSatisfaction': 2,
        'OverTime': 'Yes',
        'YearsAtCompany': 1,
        'DistanceFromHome': 18,
        'JobLevel': 1,
        'MaritalStatus': 'Single',
        'BusinessTravel': 'Travel_Frequently',
        'EducationField': 'Marketing'
    }
    
    # Test sample with low attrition risk:
    # Older, Married, no Overtime, high satisfaction, high monthly income
    low_risk_sample = {
        'Age': 45,
        'Department': 'Research & Development',
        'JobRole': 'Manager',
        'MonthlyIncome': 15000,
        'JobSatisfaction': 4,
        'EnvironmentSatisfaction': 4,
        'RelationshipSatisfaction': 4,
        'OverTime': 'No',
        'YearsAtCompany': 12,
        'DistanceFromHome': 3,
        'JobLevel': 4,
        'MaritalStatus': 'Married',
        'BusinessTravel': 'Travel_Rarely',
        'EducationField': 'Life Sciences'
    }
    
    samples = {
        "High-Risk Test Profile (Overtime, Low Income, Low Satisfaction)": high_risk_sample,
        "Low-Risk Test Profile (Manager, High Income, High Satisfaction)": low_risk_sample
    }
    
    for label, sample in samples.items():
        print("\n" + "="*80)
        print(f" PROFILE: {label}")
        print("="*80)
        for k, v in sample.items():
            print(f"  - {k:<25}: {v}")
            
        # Preprocess
        processed_sample = preprocess_single_sample(sample, label_encoders, scaler, medians, modes, cols_to_scale)
        
        # Predict
        prob = model.predict_proba(processed_sample)[0, 1]
        prediction = model.predict(processed_sample)[0]
        
        risk_level = "HIGH RISK" if prob >= 0.50 else "MODERATE RISK" if prob >= 0.25 else "LOW RISK"
        
        print("-" * 50)
        print(f" Predicted Attrition Probability : {prob * 100:.2f}%")
        print(f" Attrition Risk Categorization   : {risk_level}")
        print(f" Prediction Decision (1=Left, 0=Stay): {int(prediction)}")
        print("="*80)

if __name__ == "__main__":
    main()
