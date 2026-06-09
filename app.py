import json
import sys
import types
import os

# Get the absolute path to the notebook
notebook_path = os.path.join(os.path.dirname(__file__), "notebooks", "3_Full_Code.ipynb")

# Load the notebook
with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Extract code cells
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

# The notebook cells correspond to:
# Index 0: data_builder.py
# Index 1: train_models.py
# Index 2: predictor.py
# Index 3: app.py

# 1. Create a dummy module for 'predictor' to satisfy imports
predictor_module = types.ModuleType("predictor")
sys.modules["predictor"] = predictor_module

# 2. Execute the predictor cell's code in the context of the dummy module
exec("".join(code_cells[2]["source"]), predictor_module.__dict__)

# 3. Execute the app.py cell's code in the global scope so Streamlit renders it
exec("".join(code_cells[3]["source"]), globals())
