import streamlit as st
import pandas as pd
from predictor import get_drug_list, predict, get_shap_chart, DRUG_DB, SEVERITY_COLOR

# Page config
st.set_page_config(page_title="Drug Interaction Checker", page_icon="💊", layout="centered")

# Category names mapping
CAT_MAP = {
    0: "Anticoagulant", 1: "Antibiotic", 2: "NSAID", 3: "SSRI", 
    4: "Beta-blocker", 5: "ACE Inhibitor/Antidiabetic", 6: "Statin", 
    7: "Opioid", 8: "Antifungal", 9: "Antiviral", 10: "PPI",
    11: "PDE5 Inhibitor", 12: "Thyroid Hormone", 13: "Analgesic", 14: "Antiarrhythmic",
    15: "Calcium Channel Blocker", 16: "ARB"
}

# Custom CSS
st.markdown("""
<style>
.severity-badge {
    display: inline-block;
    padding: 0.5em 1em;
    font-weight: bold;
    color: white;
    border-radius: 9999px;
    text-align: center;
    margin-bottom: 1em;
}
.drug-card {
    background-color: rgba(128, 128, 128, 0.1);
    padding: 1.5em;
    border-radius: 10px;
    margin-bottom: 1em;
}
.disclaimer {
    font-size: 0.8em;
    color: #6c757d;
    text-align: center;
    margin-top: 3em;
    padding-top: 1em;
    border-top: 1px solid #dee2e6;
}
</style>
""", unsafe_allow_html=True)

# 1. Header
st.title("💊 Drug Interaction Checker")
st.caption("Pure Machine Learning Backend • Random Forest & XGBoost • SHAP Explainability")

# 6. Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This application uses two Machine Learning models to predict drug interactions:
    
    **Model A (Random Forest)**
    Predicts if an interaction exists (0 or 1) based on shared metabolic pathways, half-lives, and drug classes.
    
    **Model B (XGBoost)**
    Grades the severity of the interaction (Mild, Moderate, Severe) if one is detected.
    
    **SHAP (Explainable AI)**
    The chart explains *why* the model made its decision by showing how each feature contributed to the final probability.
    """)

# 2. Selectors
drugs = get_drug_list()

col1, col2 = st.columns(2)
with col1:
    drug_a = st.selectbox("Select Drug A", options=drugs)
with col2:
    # Exclude drug_a from drug_b options
    drug_b = st.selectbox("Select Drug B", options=[d for d in drugs if d != drug_a])

# 3. Drug info cards
col1, col2 = st.columns(2)
for col, drug_name in zip([col1, col2], [drug_a, drug_b]):
    info = DRUG_DB[drug_name]
    cat_name = CAT_MAP.get(info['cat'], "Unknown")
    enzyme = info['enzyme'] if info['enzyme'] else "None"
    half_life = info['half_life']
    use_case = info.get('use_case', 'Unknown')
    
    with col:
        st.markdown(f"""
        <div class="drug-card">
            <h4 style="margin-top: 0;">{drug_name}</h4>
            <strong>Class:</strong> {cat_name}<br>
            <strong>Use Case:</strong> {use_case}<br>
            <strong>Enzyme:</strong> {enzyme}<br>
            <strong>Half-life:</strong> {half_life} hours
        </div>
        """, unsafe_allow_html=True)

# 4. Action Button
if st.button("🔍 Check Interaction", type="primary", use_container_width=True):
    # 5. On button click
    with st.spinner("Analyzing ML features..."):
        try:
            result = predict(drug_a, drug_b)
            
            st.divider()
            
            # Interaction probability
            prob = result["interaction_probability"]
            st.metric("Interaction Probability", f"{prob:.1f}%")
            st.progress(prob / 100.0)
            
            # Severity badge
            severity_label = result["severity_label"]
            severity_color = result["severity_color"]
            st.markdown(f"""
            <div class="severity-badge" style="background-color: {severity_color};">
                Severity: {severity_label}
            </div>
            """, unsafe_allow_html=True)
            
            # Warning or success blocks
            if result["interacts"] == 1:
                df_features = result["features"]
                same_enzyme = df_features["same_enzyme"].iloc[0] == 1
                both_blood = df_features["both_blood_thinners"].iloc[0] == 1
                combined_hl = df_features["half_life_sum"].iloc[0]
                enzyme_inhib = df_features["enzyme_inhibitor_present"].iloc[0] == 1
                
                # Paragraph 1: Mechanism
                p1_mechanisms = []
                if same_enzyme:
                    p1_mechanisms.append("share the same metabolic enzyme")
                if enzyme_inhib:
                    p1_mechanisms.append("involve an enzyme inhibitor")
                if both_blood:
                    p1_mechanisms.append("affect blood clotting mechanisms")
                
                mech_str = " and ".join(p1_mechanisms) if p1_mechanisms else "have a specific pharmacodynamic interaction"
                para1 = f"The Machine Learning model has detected a potential interaction between **{drug_a}** and **{drug_b}**. This alert is primarily triggered because these medications {mech_str}. When taken together, this can alter how your body processes the drugs, potentially leading to increased concentrations in your bloodstream or altering their intended effectiveness."
                
                # Paragraph 2: Details & Clinical impact
                p2_details = []
                if combined_hl > 50:
                    p2_details.append(f"Because the combined half-life of these drugs is quite high ({combined_hl} hours), they will remain active in your system for a prolonged period, meaning the interaction risk is sustained over time.")
                if both_blood:
                    p2_details.append("You may be at a significantly higher risk for serious internal bleeding or bruising.")
                if enzyme_inhib or same_enzyme:
                    p2_details.append("This could lead to toxic accumulation, increasing the risk of severe side effects associated with either medication.")
                
                if not p2_details:
                    p2_details.append("This combination may cause unexpected adverse effects or reduce the therapeutic benefits of your treatment.")
                
                detail_str = " ".join(p2_details)
                para2 = f"**Clinical Details:** {detail_str} It is highly recommended that you consult a pharmacist or your prescribing doctor before starting this combination to discuss potential dose adjustments or alternative therapies."
                
                st.warning(f"**⚠️ Interaction Detected**\n\n{para1}\n\n{para2}")
            else:
                para1 = f"Based on the trained model, there is no significant pharmacological interaction detected between **{drug_a}** and **{drug_b}**. These medications do not appear to share conflicting metabolic pathways or exhibit compounding risk factors like shared enzyme inhibition."
                para2 = f"**Clinical Details:** While the machine learning assessment predicts a low risk, individual patient factors such as genetics, age, and organ function play a critical role in drug metabolism. You should continue taking them as prescribed, but always consult with a medical professional if you experience any unexpected symptoms."
                
                st.success(f"**✅ No Significant Interaction Detected**\n\n{para1}\n\n{para2}")
                
            # SHAP Chart
            st.subheader("Model Decision Explained (SHAP)")
            st.caption("Features pushing right (red) increase interaction risk. Features pushing left (blue) decrease it.")
            fig = get_shap_chart(result)
            st.pyplot(fig)
            
            # Raw features
            with st.expander("📋 See raw feature values"):
                st.dataframe(result["features"])
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")

# 7. Footer disclaimer
st.markdown('<div class="disclaimer">⚠️ Not a substitute for medical advice. This is a demonstration of Machine Learning capabilities.</div>', unsafe_allow_html=True)
