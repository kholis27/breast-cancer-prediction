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

# Membaca dataset
df = pd.read_csv(
    BASE_DIR / "dataset/breast_cancer_wisconsin.csv"
)

# Membersihkan nama kolom
df.columns = df.columns.str.strip()

# Membaca fitur
X = df[fitur].apply(pd.to_numeric, errors="coerce")

# Membersihkan label diagnosis
diagnosis = (
    df["diagnosis"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Mengubah label menjadi angka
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

# Mengambil data yang valid
valid = y.isin([0, 1])
X = X.loc[valid]
y = y.loc[valid].astype(int)

# Validasi dataset
if len(y) < 10:
    st.error("Jumlah data valid terlalu sedikit.")
    st.stop()
