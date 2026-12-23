import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Prediksi Tumor Payudara",
    page_icon="🏥",
    layout="wide"
)

# Membaca metadata
with open(BASE_DIR / "model" / "metadata.json",
          encoding="utf-8") as file:
    metadata = json.load(file)

fitur = metadata["fitur"]

# Memuat model asli
@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "model" / "model_tumor.joblib"
    )

try:
    model = load_model()
except Exception as e:
    st.error("Model gagal dimuat.")
    st.exception(e)
    st.stop()

# Dashboard
st.title("🏥 Prediksi Tumor Payudara")

st.sidebar.header("Informasi Model")
st.sidebar.write(metadata["nama_model"])

st.sidebar.metric(
    "Accuracy", f'{metadata["accuracy"]:.2%}'
)

st.sidebar.metric(
    "F1-Score", f'{metadata["f1_score"]:.2%}'
)

st.sidebar.metric(
    "ROC-AUC", f'{metadata["roc_auc"]:.2%}'
)

# Dataset
df = pd.read_csv(
    BASE_DIR / "dataset" /
    "breast_cancer_wisconsin.csv"
)

st.subheader("Input Karakteristik Tumor")

nilai_input = {}
kolom = st.columns(3)

for i, nama in enumerate(fitur):
    default = float(
        pd.to_numeric(df[nama], errors="coerce").median()
    )

    with kolom[i % 3]:
        nilai_input[nama] = st.number_input(
            nama,
            value=default,
            format="%.5f"
        )

# Prediksi
if st.button("Prediksi Tumor", type="primary"):
    data = pd.DataFrame([nilai_input], columns=fitur)
    hasil = int(model.predict(data)[0])

    st.subheader("Hasil Prediksi")

    if hasil == 1:
        st.error("Malignant (Ganas)")
    else:
        st.success("Benign (Jinak)")

    if hasattr(model, "predict_proba"):
        probabilitas = model.predict_proba(data)[0]
        st.write(
            f"Probabilitas kelas prediksi: "
            f"{max(probabilitas):.2%}"
        )

st.caption("Demonstrasi akademik, bukan alat diagnosis medis.")