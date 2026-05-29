import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import numpy as np

# Import your preprocessing function
from preprocessing import preprocess_data

# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Create directories if they don't exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

print(f"Project root: {BASE_DIR}")
print(f"Model directory: {MODEL_DIR}")

# Get processed data
print("\n📊 Loading and preprocessing data...")
X_train, X_test, y_train, y_test = preprocess_data()

# Check for NaN values
print(f"\n🔍 Checking for NaN values...")
print(f"   X_train NaN count: {np.isnan(X_train).sum()}")
print(f"   X_test NaN count: {np.isnan(X_test).sum()}")
print(f"   y_train NaN count: {pd.Series(y_train).isna().sum()}")
print(f"   y_test NaN count: {pd.Series(y_test).isna().sum()}")

if np.isnan(X_train).sum() > 0:
    print("❌ ERROR: NaN values found! Filling with 0...")
    X_train = np.nan_to_num(X_train)
    X_test = np.nan_to_num(X_test)

# Train model
print("\n🤖 Training model...")
model = LogisticRegression(
    max_iter=1000, 
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)

# Save model
model_path = MODEL_DIR / "churn_model.pkl"
joblib.dump(model, model_path)
print(f"✅ Model saved successfully to {model_path}")

# Save the model with preprocessing pipeline for easy prediction
full_pipeline = {
    'preprocessor': joblib.load(PROCESSED_DATA_DIR / "preprocessor.pkl"),
    'model': model
}
joblib.dump(full_pipeline, MODEL_DIR / "full_pipeline.pkl")
print(f"✅ Full pipeline saved to {MODEL_DIR / 'full_pipeline.pkl'}")

# Evaluate
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("\n" + "="*50)
print("MODEL EVALUATION")
print("="*50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("="*50)