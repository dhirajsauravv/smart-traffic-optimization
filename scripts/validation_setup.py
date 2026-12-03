"""Record exact runtime package versions for experiment reproduction."""
import importlib.metadata as metadata
import platform
from pathlib import Path
from src.utils.config import ROOT
def manifest():
    names="numpy pandas scikit-learn scipy joblib xgboost matplotlib seaborn plotly streamlit".split()
    return {"python":platform.python_version(),**{k:metadata.version(k) for k in names}}

