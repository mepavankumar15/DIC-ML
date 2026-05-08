# 💊 Drug Interaction Checker

A Machine Learning powered web application that predicts pharmacological interactions between medications. It utilizes a Random Forest classifier to detect potential interactions and an XGBoost model to grade the severity. 

![Screenshot Placeholder](screenshot.png)

## 🚀 Live Demo
[Link to your Streamlit Cloud deployment here]

## 🧠 How it Works
1. **Feature Engineering:** Drugs are mapped to their categories, half-lives, and metabolic enzymes (e.g., CYP3A4, CYP2C9).
2. **Detection (Random Forest):** Evaluates shared metabolic pathways and cumulative risks (like combined half-life and bleeding risks).
3. **Severity Grading (XGBoost):** Classifies detected interactions into Mild, Moderate, or Severe.
4. **Explainable AI (SHAP):** Visualizes exactly how each pharmacological feature influenced the model's final prediction.

## ☁️ Streamlit Cloud Deployment

This repository is perfectly configured for a 1-click deployment to Streamlit Cloud. 

**Important:** The `models/` directory containing the trained `.pkl` files and dataset is committed to the repository. Do not ignore them in your `.gitignore`. Streamlit Cloud relies on these pre-trained models to serve predictions instantly without having to retrain the models every time the server boots up.

## 💻 Local Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd drug_checker
   ```

2. **Set up virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate models:**
   *(Note: Models are already included in the repo, but you can regenerate them if you edit the drug database)*
   ```bash
   python data_builder.py
   python train_models.py
   ```

5. **Run the app:**
   ```bash
   streamlit run app.py
   ```
