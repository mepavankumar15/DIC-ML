import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from typing import Dict, Any, List
import warnings

# Suppress sklearn warnings about feature names
warnings.filterwarnings("ignore", category=UserWarning)

# 1. DRUG_DB dictionary
DRUG_DB = {
    "Warfarin": {"cat": 0, "enzyme": "CYP2C9", "half_life": 40.0, "use_case": "Prevents blood clots (blood thinner)"},
    "Aspirin": {"cat": 2, "enzyme": "CYP2C9", "half_life": 6.0, "use_case": "Pain relief, fever reduction, and antiplatelet"},
    "Ibuprofen": {"cat": 2, "enzyme": "CYP2C9", "half_life": 2.0, "use_case": "Pain relief and inflammation reduction"},
    "Fluoxetine": {"cat": 3, "enzyme": "CYP2D6", "half_life": 96.0, "use_case": "Treats depression, OCD, and panic disorder"},
    "Metoprolol": {"cat": 4, "enzyme": "CYP2D6", "half_life": 4.0, "use_case": "Treats high blood pressure and chest pain"},
    "Lisinopril": {"cat": 5, "enzyme": None, "half_life": 12.0, "use_case": "Treats high blood pressure and heart failure"},
    "Atorvastatin": {"cat": 6, "enzyme": "CYP3A4", "half_life": 14.0, "use_case": "Lowers cholesterol to prevent heart disease"},
    "Clarithromycin": {"cat": 1, "enzyme": "CYP3A4", "half_life": 5.0, "use_case": "Treats various bacterial infections"},
    "Codeine": {"cat": 7, "enzyme": "CYP2D6", "half_life": 3.0, "use_case": "Treats mild to moderately severe pain"},
    "Fluconazole": {"cat": 8, "enzyme": "CYP3A4", "half_life": 30.0, "use_case": "Treats and prevents fungal infections"},
    "Amoxicillin": {"cat": 1, "enzyme": None, "half_life": 1.0, "use_case": "Treats bacterial infections like pneumonia"},
    "Metformin": {"cat": 5, "enzyme": None, "half_life": 6.0, "use_case": "Controls high blood sugar in type 2 diabetes"},
    "Omeprazole": {"cat": 10, "enzyme": "CYP2C19", "half_life": 1.0, "use_case": "Treats GERD and stomach ulcers"},
    "Clopidogrel": {"cat": 0, "enzyme": "CYP2C19", "half_life": 8.0, "use_case": "Prevents heart attacks and strokes"},
    "Simvastatin": {"cat": 6, "enzyme": "CYP3A4", "half_life": 2.0, "use_case": "Lowers cholesterol and triglycerides"},
    "Sildenafil": {"cat": 11, "enzyme": "CYP3A4", "half_life": 4.0, "use_case": "Treats erectile dysfunction and PAH"},
    "Levothyroxine": {"cat": 12, "enzyme": None, "half_life": 168.0, "use_case": "Treats hypothyroidism (underactive thyroid)"},
    "Paracetamol": {"cat": 13, "enzyme": None, "half_life": 2.5, "use_case": "Treats mild to moderate pain and fever"},
    "Amiodarone": {"cat": 14, "enzyme": "CYP3A4", "half_life": 1400.0, "use_case": "Treats irregular heartbeats (arrhythmias)"},
    "Diltiazem": {"cat": 15, "enzyme": "CYP3A4", "half_life": 4.5, "use_case": "Treats high blood pressure and chest pain"},
    "Losartan": {"cat": 16, "enzyme": "CYP2C9", "half_life": 2.0, "use_case": "Treats high blood pressure and protects kidneys"},
    "Escitalopram": {"cat": 3, "enzyme": "CYP2C19", "half_life": 30.0, "use_case": "Treats depression and anxiety"},
    "Tramadol": {"cat": 7, "enzyme": "CYP2D6", "half_life": 6.0, "use_case": "Treats moderate to severe pain"},
    "Ciprofloxacin": {"cat": 1, "enzyme": "CYP1A2", "half_life": 4.0, "use_case": "Treats severe bacterial infections"},
    "Pantoprazole": {"cat": 10, "enzyme": "CYP2C19", "half_life": 1.5, "use_case": "Treats acid reflux and stomach ulcers"},
    "Sertraline": {"cat": 3, "enzyme": "CYP2C19", "half_life": 26.0, "use_case": "Treats depression, OCD, and panic disorder"},
    "Apixaban": {"cat": 0, "enzyme": "CYP3A4", "half_life": 12.0, "use_case": "Prevents and treats blood clots"},
    "Rosuvastatin": {"cat": 6, "enzyme": "CYP2C9", "half_life": 19.0, "use_case": "Lowers high cholesterol and triglycerides"},
    "Amlodipine": {"cat": 15, "enzyme": "CYP3A4", "half_life": 40.0, "use_case": "Treats high blood pressure and chest pain"},
}

# 2. FEATURES list
FEATURES = [
    "cat_a",
    "cat_b",
    "same_enzyme",
    "half_life_sum",
    "half_life_diff",
    "same_category",
    "both_blood_thinners",
    "enzyme_inhibitor_present"
]

# 3. FEATURE_LABELS dict
FEATURE_LABELS = {
    "cat_a": "Category (Drug A)",
    "cat_b": "Category (Drug B)",
    "same_enzyme": "Shared Enzyme",
    "half_life_sum": "Combined Half-life (h)",
    "half_life_diff": "Half-life Diff (h)",
    "same_category": "Same Drug Class",
    "both_blood_thinners": "Both Blood Thinners",
    "enzyme_inhibitor_present": "Enzyme Inhibitor (CYP3A4)"
}

# 4. SEVERITY_MAP
SEVERITY_MAP = {0: "No interaction", 1: "Mild", 2: "Moderate", 3: "Severe"}

# 5. SEVERITY_COLOR
SEVERITY_COLOR = {0: "green", 1: "#f0a500", 2: "orange", 3: "red"}

# 6. Load all three pkl files at module level
try:
    rf_model = joblib.load("models/rf_model.pkl")
    xgb_model = joblib.load("models/xgb_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
except FileNotFoundError:
    rf_model, xgb_model, scaler = None, None, None

# 7. get_drug_list
def get_drug_list() -> List[str]:
    return sorted(list(DRUG_DB.keys()))

# 8. build_pair_features
def build_pair_features(drug_a: str, drug_b: str) -> pd.DataFrame:
    # Ensure consistent ordering for cat_a and cat_b as done during training
    d1, d2 = tuple(sorted([drug_a, drug_b]))
    
    info1 = DRUG_DB[d1]
    info2 = DRUG_DB[d2]
    
    cat_a = info1["cat"]
    cat_b = info2["cat"]

    # Original un-sorted objects for specific rules (though for these features it's symmetric)
    info_a = DRUG_DB[drug_a]
    info_b = DRUG_DB[drug_b]

    same_enzyme = 1 if (info_a["enzyme"] == info_b["enzyme"] and info_a["enzyme"] is not None) else 0
    half_life_sum = info_a["half_life"] + info_b["half_life"]
    half_life_diff = abs(info_a["half_life"] - info_b["half_life"])
    same_category = 1 if cat_a == cat_b else 0
    both_blood_thinners = 1 if (cat_a in [0, 2] and cat_b in [0, 2]) else 0
    enzyme_inhibitor_present = 1 if (info_a["enzyme"] == "CYP3A4" or info_b["enzyme"] == "CYP3A4") else 0

    feature_dict = {
        "cat_a": [cat_a],
        "cat_b": [cat_b],
        "same_enzyme": [same_enzyme],
        "half_life_sum": [half_life_sum],
        "half_life_diff": [half_life_diff],
        "same_category": [same_category],
        "both_blood_thinners": [both_blood_thinners],
        "enzyme_inhibitor_present": [enzyme_inhibitor_present]
    }
    
    return pd.DataFrame(feature_dict)[FEATURES]

# 9. predict
def predict(drug_a: str, drug_b: str) -> Dict[str, Any]:
    if not rf_model or not xgb_model or not scaler:
        raise RuntimeError("Models are not loaded. Ensure train_models.py has been run.")

    df_features = build_pair_features(drug_a, drug_b)
    features_scaled = scaler.transform(df_features)

    # Use threshold of 0.4 for Random Forest prediction
    prob = rf_model.predict_proba(features_scaled)[0][1]
    interacts = 1 if prob >= 0.4 else 0

    severity = 0
    if interacts == 1:
        # XGBoost was trained on positive pairs (1 and 2), shifted to 0 and 1
        xgb_pred = xgb_model.predict(features_scaled)[0]
        severity = int(xgb_pred + 1)
    
    return {
        "drug_a": drug_a,
        "drug_b": drug_b,
        "interacts": interacts,
        "interaction_probability": float(prob),
        "severity": severity,
        "severity_label": SEVERITY_MAP[severity],
        "severity_color": SEVERITY_COLOR[severity],
        "features": df_features,
        "features_scaled": features_scaled
    }

# 10. get_shap_chart
def get_shap_chart(result: Dict[str, Any]) -> plt.Figure:
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(result["features_scaled"])
    
    # Extract SHAP values for the positive class (interacts=1)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1][0]
    else:
        if len(shap_values.shape) == 3: # (samples, classes, features)
            shap_vals = shap_values[0, 1, :]
        else:
            shap_vals = shap_values[0]

    feature_names = [FEATURE_LABELS[f] for f in FEATURES]
    feature_vals = result["features"].iloc[0].values
    
    y_labels = [f"{name}\n({val:.1f})" if isinstance(val, float) else f"{name}\n({int(val)})" 
                for name, val in zip(feature_names, feature_vals)]
    
    sort_idx = np.argsort(np.abs(shap_vals))
    shap_vals_sorted = shap_vals[sort_idx]
    y_labels_sorted = [y_labels[i] for i in sort_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    
    colors = ['red' if val > 0 else 'blue' for val in shap_vals_sorted]
    
    ax.barh(y_labels_sorted, shap_vals_sorted, color=colors, edgecolor='none')
    
    ax.axvline(0, color='gray', linewidth=1, linestyle='--')
    ax.set_xlabel('SHAP Value (Impact on interaction probability)')
    ax.set_title('Why did the model predict this?\nRed = Pushes towards interaction | Blue = Pushes against')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    return fig
