"""Streamlit app - Engine Predictive Maintenance.

Loads the model committed to the repository by the GitHub Actions pipeline,
collects sensor readings, stores them in a DataFrame and predicts whether the
engine needs maintenance.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "best_model.joblib"
METADATA_FILE = ROOT / "models" / "model_metadata.json"

# Sensor inputs: (label, unit, min, max, default, step) - ranges cover the training data
SENSORS = {
    "engine_rpm":       ("Engine RPM", "rpm", 0.0, 2500.0, 746.0, 10.0),
    "lub_oil_pressure": ("Lub oil pressure", "bar", 0.0, 8.0, 3.16, 0.05),
    "fuel_pressure":    ("Fuel pressure", "bar", 0.0, 22.0, 6.20, 0.1),
    "coolant_pressure": ("Coolant pressure", "bar", 0.0, 8.0, 2.17, 0.05),
    "lub_oil_temp":     ("Lub oil temperature", "°C", 60.0, 100.0, 76.8, 0.1),
    "coolant_temp":     ("Coolant temperature", "°C", 55.0, 150.0, 78.3, 0.1),
}
# Observed training ranges, used to warn about out-of-distribution readings
TRAIN_RANGE = {"engine_rpm": (61, 2239), "lub_oil_pressure": (0.0, 7.27), "fuel_pressure": (0.0, 21.14),
               "coolant_pressure": (0.0, 7.48), "lub_oil_temp": (71.3, 89.6), "coolant_temp": (61.7, 118.4)}

st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="🔧", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_FILE)
    meta = json.loads(METADATA_FILE.read_text()) if METADATA_FILE.exists() else {}
    return model, meta


def predict(model, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out["failure_probability"] = model.predict_proba(df[list(SENSORS)])[:, 1].round(3)
    out["prediction"] = (out["failure_probability"] >= threshold).map({True: "Needs maintenance", False: "Normal"})
    return out


try:
    model, meta = load_model()
except FileNotFoundError:
    st.error("Model file not found. Run the GitHub Actions pipeline so it commits models/best_model.joblib.")
    st.stop()

st.title("🔧 Engine Predictive Maintenance")
st.caption("Predicts whether an engine is operating normally or needs maintenance, from six sensor readings.")

with st.sidebar:
    st.header("Model")
    st.write(f"**Algorithm:** {meta.get('model_name', 'n/a')}")
    tm = meta.get("test_metrics", {})
    if tm:
        st.write(f"**Test ROC-AUC:** {tm.get('roc_auc', 0):.3f}")
        st.write(f"**Recall (faulty):** {tm.get('recall_faulty', 0):.3f}")
        st.write(f"**Accuracy:** {tm.get('accuracy', 0):.3f}")
    st.write(f"**Trained:** {meta.get('trained_at_utc', 'n/a')}")
    st.divider()
    threshold = st.slider("Alert threshold (failure probability)", 0.30, 0.80, 0.50, 0.01,
                          help="Lower = catch more failures but more false alarms; higher = fewer alarms.")

tab_single, tab_batch = st.tabs(["Single engine", "Batch (CSV upload)"])

with tab_single:
    cols = st.columns(3)
    values = {}
    for i, (key, (label, unit, lo, hi, default, step)) in enumerate(SENSORS.items()):
        values[key] = cols[i % 3].number_input(f"{label} ({unit})", min_value=lo, max_value=hi,
                                               value=default, step=step, key=key)

    input_df = pd.DataFrame([values])          # inputs saved into a DataFrame
    st.subheader("Input readings")
    st.dataframe(input_df, hide_index=True, width="stretch")

    if st.button("Predict engine condition", type="primary"):
        res = predict(model, input_df, threshold).iloc[0]
        p = float(res["failure_probability"])
        if res["prediction"] == "Needs maintenance":
            st.error(f"⚠️ **Needs maintenance** - failure probability {p:.1%} (threshold {threshold:.0%}). "
                     "Schedule an inspection before the next duty cycle.")
        else:
            st.success(f"✅ **Operating normally** - failure probability {p:.1%} (threshold {threshold:.0%}).")
        st.progress(min(max(p, 0.0), 1.0))
        out_of_range = [SENSORS[k][0] for k, (lo, hi) in TRAIN_RANGE.items() if not lo <= values[k] <= hi]
        if out_of_range:
            st.warning("Outside the range seen in training (treat with caution): " + ", ".join(out_of_range))

with tab_batch:
    st.write("Upload a CSV with columns: `" + "`, `".join(SENSORS) + "`")
    file = st.file_uploader("Sensor readings CSV", type="csv")
    if file is not None:
        batch = pd.read_csv(file)
        missing = [c for c in SENSORS if c not in batch.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            scored = predict(model, batch, threshold)
            n_alert = int((scored["prediction"] == "Needs maintenance").sum())
            st.metric("Engines flagged for maintenance", f"{n_alert} / {len(scored)}")
            st.dataframe(scored, hide_index=True, width="stretch")
            st.download_button("Download predictions", scored.to_csv(index=False), "predictions.csv", "text/csv")
