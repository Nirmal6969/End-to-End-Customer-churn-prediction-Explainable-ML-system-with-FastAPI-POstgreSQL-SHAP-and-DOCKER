import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed"

def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop("customerID", axis=1)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()
    return df

def preprocess_data():
    df = load_and_clean_data()
    
    # Define columns
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    multi_cat_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod"
    ]
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    
    # Apply binary mappings
    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    
    # Prepare feature matrix X and target y
    X = df.drop("Churn", axis=1)
    y = df["Churn"].map({"Yes": 1, "No": 0})  # Convert target to binary
    
    # Create column transformer for preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('numeric', StandardScaler(), numeric_cols),
            ('binary', 'passthrough', binary_cols + ['gender', 'SeniorCitizen']),
            ('categorical', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), multi_cat_cols)
        ]
    )
    
    # Apply preprocessing
    X_processed = preprocessor.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Save preprocessing components
    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PROCESSED_DATA_PATH / "preprocessor.pkl")
    
    # Save processed data for backup
    pd.DataFrame(X_train).to_csv(PROCESSED_DATA_PATH / "X_train.csv", index=False)
    pd.DataFrame(X_test).to_csv(PROCESSED_DATA_PATH / "X_test.csv", index=False)
    pd.DataFrame(y_train).to_csv(PROCESSED_DATA_PATH / "y_train.csv", index=False)
    pd.DataFrame(y_test).to_csv(PROCESSED_DATA_PATH / "y_test.csv", index=False)
    
    print(f"✅ Preprocessing complete!")
    print(f"   Training set shape: {X_train.shape}")
    print(f"   Test set shape: {X_test.shape}")
    print(f"   Features: {X_processed.shape[1]} features after encoding")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    preprocess_data()