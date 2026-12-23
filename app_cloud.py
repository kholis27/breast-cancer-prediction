import streamlit as st
import pandas as pd
import json
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Tumor Payudara",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Membaca metadata
with open(BASE_DIR / "model/metadata.json",
          encoding="utf-8") as file:
    metadata = json.load(file)

fitur = metadata["fitur"]

# Membaca dataset
df = pd.read_csv(
    BASE_DIR / "dataset/breast_cancer_wisconsin.csv"
)

df.columns = df.columns.str.strip()

# Membersihkan label diagnosis
diagnosis = (
    df["diagnosis"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Encoding target
y = diagnosis.map({
    "benign": 0,
    "malignant": 1,
    "b": 0,
    "m": 1,
    "0": 0,
    "1": 1,
    "0.0": 0,
    "1.0": 1
})

X = df[fitur].apply(pd.to_numeric, errors="coerce")

valid = y.isin([0, 1])
X = X.loc[valid]
y = y.loc[valid].astype(int)

if len(y) < 10 or y.nunique() < 2:
    st.error("Dataset tidak mencukupi untuk pelatihan.")
    st.stop()

# Pelatihan model
@st.cache_resource
def latih_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(random_state=42)
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)

    return model, accuracy, f1, auc

model, accuracy, f1, auc = latih_model(X, y)

# Tampilan dashboard
st.title("🏥 Prediksi Tumor Payudara")
st.subheader("Breast Cancer Prediction")

st.write("Model: Gradient Boosting Classifier")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("F1 Score", f"{f1:.2%}")
col3.metric("ROC AUC", f"{auc:.4f}")

st.divider()

st.subheader("Input Data Prediksi")

input_data = {}

col1, col2 = st.columns(2)

for i, nama in enumerate(fitur):
    nilai = X[nama].median()
    if pd.isna(nilai):
        nilai = 0.0

    with col1 if i % 2 == 0 else col2:
        input_data[nama] = st.number_input(
            nama.replace("_", " ").title(),
            value=float(nilai),
            format="%.5f"
        )

if st.button("Prediksi Tumor"):
    data_baru = pd.DataFrame([input_data])[fitur]

    hasil = model.predict(data_baru)[0]
    probabilitas = model.predict_proba(data_baru)[0][1]

    st.subheader("Hasil Prediksi")

    if hasil == 0:
        st.success("Benign (Jinak)")
    else:
        st.warning("Malignant (Ganas)")

    st.write(
        f"Probabilitas kelas malignant: "
        f"{probabilitas:.2%}"
    )

st.divider()

st.caption(
    "Aplikasi ini merupakan proyek akademik Machine Learning "
    "dan bukan alat diagnosis medis."
)
