import streamlit as st
import pandas as pd
import json
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Prediksi Tumor Payudara",
    page_icon="🏥",
    layout="wide"
)

# Membaca daftar fitur
with open(BASE_DIR / "model/metadata.json",
          encoding="utf-8") as file:
    metadata = json.load(file)

fitur = metadata["fitur"]

# Membaca dataset
df = pd.read_csv(
    BASE_DIR / "dataset/breast_cancer_wisconsin.csv"
)

X = df[fitur].apply(pd.to_numeric, errors="coerce")
y = df["diagnosis"].map({"B": 0, "M": 1})

# Mendukung target yang sudah berbentuk angka
if y.isna().all():
    y = pd.to_numeric(df["diagnosis"], errors="coerce")

valid = y.isin([0, 1])
X = X.loc[valid]
y = y.loc[valid].astype(int)

@st.cache_resource
def latih_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(random_state=42)
    )

    model.fit(X_train, y_train)

    prediksi = model.predict(X_test)
    probabilitas = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, prediksi)
    f1 = f1_score(y_test, prediksi)
    auc = roc_auc_score(y_test, probabilitas)

    return model, accuracy, f1, auc

model, accuracy, f1, auc = latih_model(X, y)

st.title("🏥 Prediksi Tumor Payudara")

st.sidebar.header("Informasi Model")
st.sidebar.write("Gradient Boosting")
st.sidebar.metric("Accuracy", f"{accuracy:.2%}")
st.sidebar.metric("F1-Score", f"{f1:.2%}")
st.sidebar.metric("ROC-AUC", f"{auc:.2%}")

st.subheader("Input Karakteristik Tumor")

nilai_input = {}
kolom = st.columns(3)

for i, nama in enumerate(fitur):
    default = X[nama].median()

    if pd.isna(default):
        default = 0.0

    with kolom[i % 3]:
        nilai_input[nama] = st.number_input(
            nama,
            value=float(default),
            format="%.5f"
        )

if st.button("Prediksi Tumor", type="primary"):
    data = pd.DataFrame([nilai_input], columns=fitur)
    hasil = int(model.predict(data)[0])

    st.subheader("Hasil Prediksi")

    if hasil == 1:
        st.error("Malignant (Ganas)")
    else:
        st.success("Benign (Jinak)")

    st.write(
        f"Probabilitas kelas ganas: "
        f"{model.predict_proba(data)[0, 1]:.2%}"
    )

st.caption("Demonstrasi akademik, bukan alat diagnosis medis.")