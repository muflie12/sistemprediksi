
import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    return joblib.load("model_final.pkl")


bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
selected_features = bundle["features"]
threshold = bundle["threshold"]

X_test = bundle["X_test"]
y_test = bundle["y_test"]

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.title {
    font-size: 42px;
    font-weight: bold;
    color: #1e3a8a;
}

.subtitle {
    font-size: 18px;
    color: #64748b;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================
st.markdown(
    "<div class='title'>🏦 Credit Risk Prediction System</div>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='subtitle'>
    Prediksi risiko gagal bayar nasabah menggunakan
    algoritma K-Nearest Neighbors (KNN)
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# =========================================================
# MODEL PERFORMANCE
# =========================================================

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= threshold).astype(int)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

st.subheader("📈 Performa Model")

m1, m2, m3, m4, m5 = st.columns(5)

with m1:
    st.metric("Accuracy", f"{accuracy:.2%}")

with m2:
    st.metric("Precision", f"{precision:.2%}")

with m3:
    st.metric("Recall", f"{recall:.2%}")

with m4:
    st.metric("F1-Score", f"{f1:.2%}")

with m5:
    st.metric("ROC-AUC", f"{roc_auc:.3f}")

if roc_auc >= 0.90:
    st.success(f"ROC-AUC = {roc_auc:.3f} (Excellent)")
elif roc_auc >= 0.80:
    st.info(f"ROC-AUC = {roc_auc:.3f} (Good)")
elif roc_auc >= 0.70:
    st.warning(f"ROC-AUC = {roc_auc:.3f} (Fair)")
else:
    st.error(f"ROC-AUC = {roc_auc:.3f} (Poor)")

st.divider()

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("📘 Informasi Sistem")

st.sidebar.success("""
Dataset:
Give Me Some Credit

Algoritma:
K-Nearest Neighbors (KNN)

Fitur yang Digunakan:
• NumberOfTime30-59DaysPastDueNotWorse
• NumberOfTimes90DaysLate
• Age
• NumberOfTime60-89DaysPastDueNotWorse
""")

st.sidebar.info(f"""
Threshold Model:
{threshold:.2%}
""")

# =========================================================
# INPUT DATA
# =========================================================
st.subheader("📋 Input Data Nasabah")

col1, col2 = st.columns(2)

with col1:

    past_due_30_59 = st.number_input(
        "Jumlah Keterlambatan 30–59 Hari",
        min_value=0,
        max_value=20,
        value=0
    )

    late_90 = st.number_input(
        "Jumlah Keterlambatan > 90 Hari",
        min_value=0,
        max_value=20,
        value=0
    )

with col2:

    age = st.number_input(
        "Usia Nasabah",
        min_value=18,
        max_value=100,
        value=30
    )

    past_due_60_89 = st.number_input(
        "Jumlah Keterlambatan 60–89 Hari",
        min_value=0,
        max_value=20,
        value=0
    )

# =========================================================
# PREDIKSI
# =========================================================
if st.button("🔍 Prediksi Risiko Kredit"):

    input_data = pd.DataFrame({
        "NumberOfTime30-59DaysPastDueNotWorse": [past_due_30_59],
        "NumberOfTimes90DaysLate": [late_90],
        "age": [age],
        "NumberOfTime60-89DaysPastDueNotWorse": [past_due_60_89]
    })

    input_scaled = scaler.transform(input_data)

    probability = model.predict_proba(input_scaled)[0][1]
    prediction = int(probability >= threshold)

    st.divider()

    st.subheader("📊 Hasil Prediksi")

    result1, result2 = st.columns(2)

    with result1:
        st.metric(
            "Probabilitas Gagal Bayar",
            f"{probability:.2%}"
        )

    with result2:
        st.metric(
            "Threshold",
            f"{threshold:.2%}"
        )

    st.progress(float(probability))

    st.divider()

    if prediction == 1:
        st.error(
            f"⚠️ RISIKO TINGGI\n\n"
            f"Probabilitas gagal bayar sebesar {probability:.2%}"
        )
    else:
        st.success(
            f"✅ RISIKO RENDAH\n\n"
            f"Probabilitas gagal bayar sebesar {probability:.2%}"
        )

    st.subheader("🧠 Interpretasi")

    if probability >= 0.70:
        st.warning(
            "Nasabah memiliki tingkat risiko sangat tinggi. "
            "Disarankan dilakukan analisis kredit lanjutan sebelum "
            "pengambilan keputusan."
        )

    elif probability >= 0.40:
        st.info(
            "Nasabah memiliki tingkat risiko sedang dan "
            "memerlukan pengawasan lebih lanjut."
        )

    else:
        st.success(
            "Nasabah memiliki tingkat risiko rendah dan "
            "relatif aman berdasarkan model prediksi."
        )

# =========================================================
# FOOTER
# =========================================================
st.divider()

st.caption("""
Credit Risk Prediction System

Metode:
K-Nearest Neighbors (KNN)

Dataset:
Give Me Some Credit

Dikembangkan untuk penelitian prediksi risiko kredit.
""")
