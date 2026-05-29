import pandas as pd
import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

def predict_new_customer(customer_data):
    """
    Predict churn for a new customer
    """
    # Load full pipeline
    pipeline_path = MODEL_DIR / "full_pipeline.pkl"
    if not pipeline_path.exists():
        print(f"❌ Pipeline not found at {pipeline_path}")
        print("Please run train.py first.")
        return None
    
    full_pipeline = joblib.load(pipeline_path)
    preprocessor = full_pipeline['preprocessor']
    model = full_pipeline['model']
    
    # Convert to DataFrame
    df = pd.DataFrame([customer_data])
    
    print("\n📝 Original customer data:")
    print(df[['gender', 'Partner', 'tenure', 'MonthlyCharges']].to_string())
    
    # Apply same mappings as in training
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})
    
    if "gender" in df.columns:
        df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    
    if "Churn" in df.columns:
        df = df.drop("Churn", axis=1)
    
    # Transform using preprocessor
    X_transformed = preprocessor.transform(df)
    
    # Make prediction
    prediction = model.predict(X_transformed)[0]
    probability = model.predict_proba(X_transformed)[0][1]
    
    return {
        'churn_prediction': 'Yes' if prediction == 1 else 'No',
        'churn_probability': probability,
        'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.5 else 'Low'
    }

if __name__ == "__main__":
    # Sample new customer
    new_customer = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 12,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'DSL',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 70.0,
        'TotalCharges': 840.0
    }
    
    result = predict_new_customer(new_customer)
    
    if result:
        print("\n" + "="*50)
        print("CUSTOMER CHURN PREDICTION")
        print("="*50)
        print(f"Prediction: {result['churn_prediction']}")
        print(f"Probability: {result['churn_probability']:.2%}")
        print(f"Risk Level: {result['risk_level']}")
        
        if result['churn_prediction'] == 'Yes':
            print("\n⚠️  RECOMMENDATION: Customer at risk of churning!")
            print("   Consider offering retention discounts.")
        else:
            print("\n✅ RECOMMENDATION: Customer likely to stay.")
        print("="*50)