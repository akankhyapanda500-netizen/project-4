# HR Attrition Prediction System

An end-to-end Machine Learning pipeline and interactive HR dashboard to identify, analyze, and predict employee attrition risk.

## Project Structure
* `eda.py` - Phase 1: Data Ingestion & Exploratory Data Analysis.
* `feature_engineering.py` - Phase 2: Data Preprocessing, Cleaning, & Feature Engineering.
* `attrition_drivers.py` - Phase 3: Exploratory Analysis of Attrition Drivers.
* `model_training.py` - Phase 4: Model Training, Selection, and Risk Scoring.
* `streamlit_dashboard.py` - Phase 5: Interactive Streamlit Reporting Dashboard.
* `predict.py` - Unified CLI Inference / Prediction script.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit plotly tabulate
   ```

2. **Execute Pipeline (Phases 1-4)**:
   ```bash
   # Run EDA (generates initial synthetic dataset 'hr_data.csv' if missing)
   python eda.py

   # Clean and Engineer Features (creates 'data/processed_hr_data.csv')
   python feature_engineering.py

   # Explore Attrition Drivers (creates visual analytics plots in outputs/)
   python attrition_drivers.py

   # Train Models & Generate Scores (exports best_model.pkl and risk scores)
   python model_training.py
   ```

3. **Run Predictions (CLI)**:
   ```bash
   python predict.py
   ```

4. **Launch Interactive HR Dashboard (Streamlit)**:
   ```bash
   streamlit run streamlit_dashboard.py
   ```
