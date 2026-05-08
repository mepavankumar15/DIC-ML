import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings('ignore')

def train():
    df = pd.read_csv("models/drug_pairs.csv")

    X = df.drop(columns=["interacts", "severity"])
    y_interacts = df["interacts"]
    y_severity = df["severity"]
    
    # We will use the same indices for both models so they are evaluated on the same test set
    X_train, X_test, y_train_interacts, y_test_interacts, y_train_severity, y_test_severity = train_test_split(
        X, y_interacts, y_severity, test_size=0.2, random_state=42, stratify=y_interacts
    )

    # Model A: Random Forest (Target: interacts)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train_interacts)

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)
    rf.fit(X_train_smote, y_train_smote)
    
    rf_preds = rf.predict(X_test_scaled)
    print("=== Random Forest ===")
    print(classification_report(y_test_interacts, rf_preds))
    print(f"F1: {f1_score(y_test_interacts, rf_preds):.3f}\n")

    # Model B: XGBoost (Target: severity, train ONLY on interacts=1)
    # Filter training data for positive pairs only
    pos_mask_train = (y_train_interacts == 1)
    X_train_pos = X_train_scaled[pos_mask_train]
    y_train_pos = y_train_severity[pos_mask_train]
    
    # XGBoost requires labels to start at 0. Since severity is 1 or 2 for positive pairs,
    # we subtract 1 to map to {0, 1} for training.
    xgb = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, eval_metric="mlogloss", random_state=42)
    xgb.fit(X_train_pos, y_train_pos - 1)
    
    # Two-stage evaluation for XGBoost severity accuracy metrics
    xgb_preds = xgb.predict(X_test_scaled)
    
    # Cascade: If RF predicts 0, severity is 0. If RF predicts 1, use XGB prediction (+1 to remap back)
    final_severity_preds = np.where(rf_preds == 0, 0, xgb_preds + 1)
    
    print("=== XGBoost Severity ===")
    print(classification_report(y_test_severity, final_severity_preds))

    # Save models
    joblib.dump(rf, "models/rf_model.pkl")
    joblib.dump(xgb, "models/xgb_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    
    print("Models saved to /models/")

if __name__ == "__main__":
    train()
