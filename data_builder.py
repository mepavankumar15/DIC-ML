import pandas as pd
import numpy as np
import random
import os

def build_data():
    np.random.seed(42)
    random.seed(42)

    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)

    # 0=Anticoagulant, 1=Antibiotic, 2=NSAID, 3=SSRI, 4=Beta-blocker, 
    # 5=ACE Inhibitor/Antidiabetic, 6=Statin, 7=Opioid, 8=Antifungal, 9=Antiviral, 10=PPI,
    # 11=PDE5 Inhibitor, 12=Thyroid Hormone, 13=Analgesic, 14=Antiarrhythmic,
    # 15=Calcium Channel Blocker, 16=ARB
    DRUGS = {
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

    def make_pair(d1, d2):
        return tuple(sorted([d1, d2]))

    high_risk_pairs = {
        make_pair("Warfarin", "Aspirin"),
        make_pair("Warfarin", "Ibuprofen"),
        make_pair("Warfarin", "Fluconazole"),
        make_pair("Warfarin", "Clarithromycin"),
        make_pair("Fluoxetine", "Codeine"),
        make_pair("Atorvastatin", "Clarithromycin"),
        make_pair("Simvastatin", "Clarithromycin"),
        make_pair("Clopidogrel", "Omeprazole"),
        make_pair("Metoprolol", "Fluoxetine"),
        make_pair("Warfarin", "Clopidogrel"),
        make_pair("Warfarin", "Amiodarone"),
        make_pair("Simvastatin", "Amiodarone")
    }

    moderate_risk_pairs = {
        make_pair("Aspirin", "Ibuprofen"),
        make_pair("Lisinopril", "Ibuprofen"),
        make_pair("Metoprolol", "Codeine"),
        make_pair("Atorvastatin", "Fluconazole"),
        make_pair("Sildenafil", "Amiodarone")
    }
    # Note: Fluoxetine+Metoprolol is already in high risk, so it was excluded from moderate

    drug_names = list(DRUGS.keys())
    data_rows = []

    for i in range(len(drug_names)):
        for j in range(i + 1, len(drug_names)):
            d1 = drug_names[i]
            d2 = drug_names[j]
            pair = make_pair(d1, d2)
            
            info1 = DRUGS[d1]
            info2 = DRUGS[d2]
            
            cat_a = info1["cat"]
            cat_b = info2["cat"]
            
            # features
            same_enzyme = 1 if (info1["enzyme"] == info2["enzyme"] and info1["enzyme"] is not None) else 0
            half_life_sum = info1["half_life"] + info2["half_life"]
            half_life_diff = abs(info1["half_life"] - info2["half_life"])
            same_category = 1 if cat_a == cat_b else 0
            both_blood_thinners = 1 if (cat_a in [0, 2] and cat_b in [0, 2]) else 0
            enzyme_inhibitor_present = 1 if (info1["enzyme"] == "CYP3A4" or info2["enzyme"] == "CYP3A4") else 0
            
            # labels
            interacts = 0
            severity = 0
            
            if pair in high_risk_pairs:
                interacts = 1
                severity = 2
            elif pair in moderate_risk_pairs:
                interacts = 1
                severity = 1
            elif same_enzyme == 1:
                if random.random() < 0.5:
                    interacts = 1
                    severity = 1
            
            data_rows.append({
                "cat_a": cat_a,
                "cat_b": cat_b,
                "same_enzyme": same_enzyme,
                "half_life_sum": half_life_sum,
                "half_life_diff": half_life_diff,
                "same_category": same_category,
                "both_blood_thinners": both_blood_thinners,
                "enzyme_inhibitor_present": enzyme_inhibitor_present,
                "interacts": interacts,
                "severity": severity
            })

    # Add 120 synthetic non-interacting rows to balance the dataset
    for _ in range(120):
        # Generate non-interacting synthetic features
        cat_a = random.randint(0, 10)
        cat_b = random.randint(0, 10)
        same_enzyme = 0
        half_life_sum = random.uniform(2.0, 150.0)
        half_life_diff = random.uniform(0.0, half_life_sum)
        same_category = 1 if cat_a == cat_b else 0
        both_blood_thinners = 0  # Mostly 0 to avoid triggering rules
        enzyme_inhibitor_present = random.choice([0, 1])
        
        data_rows.append({
            "cat_a": cat_a,
            "cat_b": cat_b,
            "same_enzyme": same_enzyme,
            "half_life_sum": round(half_life_sum, 1),
            "half_life_diff": round(half_life_diff, 1),
            "same_category": same_category,
            "both_blood_thinners": both_blood_thinners,
            "enzyme_inhibitor_present": enzyme_inhibitor_present,
            "interacts": 0,
            "severity": 0
        })

    df = pd.DataFrame(data_rows)
    df.to_csv("models/drug_pairs.csv", index=False)

    print(f"Dataset built: {len(df)} rows")
    print("interacts")
    print(df["interacts"].value_counts())
    print("severity")
    print(df["severity"].value_counts())

if __name__ == "__main__":
    build_data()
