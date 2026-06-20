import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve, 
    confusion_matrix, precision_score, recall_score, f1_score
)

# Set visual theme
sns.set_theme(style="whitegrid")

def run_ml_pipeline(
    processed_path="data/processed_hr_data.csv", 
    raw_path="data/hr_data.csv",
    models_dir="models", 
    outputs_dir="outputs"
):
    """
    Executes Phase 4: Model Training, Evaluation, and Risk Scoring.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    # 1. Load datasets
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Processed dataset not found at '{processed_path}'.")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw dataset not found at '{raw_path}'. Needed for EmployeeID alignment.")
        
    print(f"[Ingestion] Loading processed dataset from '{processed_path}'...")
    df_proc = pd.read_csv(processed_path)
    df_raw = pd.read_csv(raw_path)
    
    # 2. Define X and y
    # Drop target and any ID/non-predictive columns if they exist in processed df
    id_cols = [col for col in ['EmployeeID', 'EmployeeNumber'] if col in df_proc.columns]
    X = df_proc.drop(columns=['AttritionFlag'] + id_cols)
    y = df_proc['AttritionFlag']
    
    # 3. Train-Test Split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[Data Split] Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # 4. Define pipelines for the models
    pipelines = {
        'Logistic Regression': Pipeline([
            ('classifier', LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
        ]),
        'Random Forest': Pipeline([
            ('classifier', RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42))
        ]),
        'Gradient Boosting': Pipeline([
            ('classifier', GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42))
        ])
    }
    
    results = []
    trained_models = {}
    roc_data = {}
    
    # 5. Model Training & Evaluation
    for name, pipeline in pipelines.items():
        print(f"\n[Training] Training model: {name}...")
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
        
        # Test Set Predictions
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        # Metrics for the "Yes/Left" class (class 1) specifically
        precision_yes = precision_score(y_test, y_pred, pos_label=1)
        recall_yes = recall_score(y_test, y_pred, pos_label=1)
        f1_yes = f1_score(y_test, y_pred, pos_label=1)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Precision': precision_yes,
            'Recall': recall_yes,
            'F1': f1_yes,
            'ROC-AUC': roc_auc,
            'CM': cm
        })
        
        # Store ROC curve metrics
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc)
        
    # Convert comparison results to DataFrame
    comparison_df = pd.DataFrame(results).drop(columns=['CM'])
    
    # Export model comparison results to CSV
    comp_csv_path = os.path.join(outputs_dir, 'model_comparison_results.csv')
    comparison_df.to_csv(comp_csv_path, index=False)
    print(f"\n[Export] Saved comparison results to '{comp_csv_path}'")
    
    # Print comparison table
    print("\n" + "="*80)
    print("                     MODEL PERFORMANCE COMPARISON (CLASS 1)")
    print("="*80)
    try:
        print(comparison_df.to_markdown(index=False))
    except ImportError:
        # Fallback table
        print("| Model               | Precision | Recall   | F1       | ROC-AUC  |")
        print("|---------------------|-----------|----------|----------|----------|")
        for _, row in comparison_df.iterrows():
            print(f"| {row['Model']:<19} | {row['Precision']:<9.4f} | {row['Recall']:<8.4f} | {row['F1']:<8.4f} | {row['ROC-AUC']:<8.4f} |")
    print("="*80)
    
    # 6. Select Best Model based on ROC-AUC
    best_row = comparison_df.loc[comparison_df['ROC-AUC'].idxmax()]
    best_model_name = best_row['Model']
    best_roc_auc = best_row['ROC-AUC']
    best_pipeline = trained_models[best_model_name]
    best_metrics = next(item for item in results if item['Model'] == best_model_name)
    
    print(f"\n[Model Selection] Best Model based on ROC-AUC: {best_model_name} (ROC-AUC = {best_roc_auc:.4f})")
    print(f"Commentary: Prioritizing Recall for the Attrition (Left) class. "
          f"The chosen model ({best_model_name}) achieves a Recall of {best_metrics['Recall']*100:.1f}%. "
          f"Missing a true attrition case is costlier than a false alarm.")
          
    # 7. Save best model
    best_model_path = os.path.join(models_dir, 'best_model.pkl')
    joblib.dump(best_pipeline, best_model_path)
    print(f"[Model Serialization] Exported best model to '{best_model_path}'")
    
    # 8. Plots for the Best Model
    
    # 8.1 Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(best_metrics['CM'], annot=True, fmt='d', cmap='Reds', cbar=False,
                xticklabels=['Stayed (0)', 'Left (1)'],
                yticklabels=['Stayed (0)', 'Left (1)'])
    plt.title(f'Confusion Matrix - {best_model_name} (Best Model)', fontsize=12, fontweight='bold', pad=10)
    plt.ylabel('Actual Label', fontsize=10)
    plt.xlabel('Predicted Label', fontsize=10)
    plt.tight_layout()
    cm_path = os.path.join(outputs_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[Plotting] Saved confusion matrix heatmap to '{cm_path}'")
    
    # 8.2 ROC Curve for the best model
    plt.figure(figsize=(8, 6))
    fpr, tpr, auc_val = roc_data[best_model_name]
    plt.plot(fpr, tpr, color='#d62728', lw=2, label=f'{best_model_name} (AUC = {auc_val:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve for Best Model ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(outputs_dir, 'roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"[Plotting] Saved ROC curve plot to '{roc_path}'")
    
    # 8.3 Feature Importance (Top 10 features)
    classifier_obj = best_pipeline.named_steps['classifier']
    if hasattr(classifier_obj, 'feature_importances_'):
        importances = classifier_obj.feature_importances_
        feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(10)
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x=feat_imp.values, y=feat_imp.index, palette='Reds_r', edgecolor='black')
        plt.title(f'Top 10 Feature Importances - Best Model ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        fi_path = os.path.join(outputs_dir, 'feature_importance.png')
        plt.savefig(fi_path, dpi=300)
        plt.close()
        print(f"[Plotting] Saved top 10 feature importances to '{fi_path}'")
    elif hasattr(classifier_obj, 'coef_'):
        # For Logistic Regression, plot coefficients
        coefs = classifier_obj.coef_[0]
        feat_coef = pd.Series(coefs, index=X.columns).abs().sort_values(ascending=False).head(10)
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x=feat_coef.values, y=feat_coef.index, palette='Reds_r', edgecolor='black')
        plt.title(f'Top 10 Feature Coefficients (Absolute Values) - Best Model ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Coefficient Magnitude', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        fi_path = os.path.join(outputs_dir, 'feature_importance.png')
        plt.savefig(fi_path, dpi=300)
        plt.close()
        print(f"[Plotting] Saved top 10 coefficients to '{fi_path}'")
        
    # 9. Generate resignation risk scores for every employee
    print(f"\n[Risk Scoring] Scoring all employees in the dataset...")
    # Predict probabilities for the entire dataset
    full_probs = best_pipeline.predict_proba(X)[:, 1]
    
    # Classify into tiers
    def get_risk_tier(prob):
        if prob > 0.6:
            return "High"
        elif prob >= 0.3:
            return "Medium"
        else:
            return "Low"
            
    # Compile the final risk scoring table aligning back to EmployeeID
    risk_scores_df = pd.DataFrame({
        'EmployeeID': df_raw['EmployeeID'],
        'risk_probability': full_probs,
        'risk_tier': [get_risk_tier(p) for p in full_probs]
    })
    
    risk_csv_path = os.path.join(outputs_dir, 'employee_risk_scores.csv')
    risk_scores_df.to_csv(risk_csv_path, index=False)
    print(f"[Export] Saved employee risk scores to '{risk_csv_path}'")
    print(f"Risk Tier Distribution:\n{risk_scores_df['risk_tier'].value_counts()}")
    
    print(f"\n[SUCCESS] Feature engineering & ML training pipeline complete. Shape: {df_proc.shape}")

if __name__ == "__main__":
    run_ml_pipeline()
