import streamlit as st
import numpy as np
import joblib 
import pandas as pd


# LANGKAH 3: OPERASIONALISASI (Model Loading & Inference)

@st.cache_resource
def load_production_artifacts():
    loaded_model = joblib.load('model_risiko_v1.joblib')
    loaded_scaler = joblib.load('scaler_risiko_v1.joblib')
    return loaded_model, loaded_scaler

try:
    model, scaler = load_production_artifacts()
except FileNotFoundError:
    st.error("❌ Berkas 'model_risiko_v1.joblib' atau 'scaler_risiko_v1.joblib' tidak ditemukan. Pastikan sudah di-upload ke GitHub.")
    st.stop()

X_train_ref = np.array([[60, 2], [70, 4], [80, 6], [90, 8], [100, 10]])
train_mean_ref = np.mean(X_train_ref) # Nilai patokan rata-rata data latihan



# ANTARMUKA UTAMA UI & FORM INPUT (Langkah 5: Etika Data / Anonimisasi)

st.set_page_config(page_title="Simulator Risiko MLOps", layout="centered")
st.title("📊 Simulator Risiko Kegagalan Sistem")
st.write("Aplikasi operasional untuk memprediksi Skor Risiko berdasarkan data sensor real-time.")
st.markdown("---")

st.sidebar.header("🕹️ Kontrol Simulator & Keamanan")
st.sidebar.subheader("🔒 Data Petugas")

input_nama_operator = st.sidebar.text_input("Nama Operator", value="Budi")
input_nik_petugas = st.sidebar.text_input("NIK Petugas", value="123456789")

st.sidebar.subheader("🎛️ Input Parameter Sensor")
suhu_input = st.sidebar.number_input("Suhu Mesin (°C)", min_value=0.0, max_value=300.0, value=85.0) 
getaran_input = st.sidebar.number_input("Getaran Mesin", min_value=0.0, max_value=100.0, value=7.0)
data_baru = np.array([[suhu_input, getaran_input]])



# LANGKAH 5: PRAKTIK ETIKA (Anonymization)

def clean_sensitive_data(nama, nik, suhu, getaran):  # Menyusun DataFrame mentah seperti raw_input di Langkah 5
    raw_input = pd.DataFrame({
        'Nama_Operator': [nama],
        'NIK_Petugas': [nik],
        'Suhu': [suhu],
        'Getaran': [getaran]
    })
    
    cols_to_remove = ['Nama_Operator', 'NIK_Petugas']   # Menghapus kolom identitas personal (PII) sebelum diproses lebih lanjut 240, 241]
    df_cleaned = raw_input.drop(columns=[c for c in cols_to_remove if c in raw_input.columns])
    return df_cleaned

final_input_df = clean_sensitive_data(input_nama_operator, input_nik_petugas, suhu_input, getaran_input)



# LANGKAH 4: IMPLEMENTASI DETREKSI DRIFT (Monitoring Module)

def check_data_drift(new_data, train_mean, threshold=2.0):
    drift = np.abs(np.mean(new_data) - np.mean(train_mean))     # Menghitung selisih rata-rata input baru terhadap rata-rata latihan 225, 228]
    if drift > threshold:
        return True, f"⚠️ WARNING: Terdeteksi Drift sebesar {drift:.2f}. Segera kalibrasi model!"
    return False, "Sistem Stabil: Data input sesuai dengan profil model."


is_drift, drift_message = check_data_drift(data_baru, train_mean_ref, threshold=2.0)  # Melakukan pengecekan kesehatan data input real-time
if is_drift:
    st.warning(drift_message)
else:
    st.success(drift_message)



# EKSEKUSI PREDIKSI (Langkah 3: Transformasi & Inference)

data_baru_scaled = scaler.transform(data_baru) # Transformasi skala data baru menggunakan objek scaler yang dimuat 
hasil_simulasi = model.predict(data_baru_scaled)  # Melakukan prediksi skor risiko menggunakan model 
st.subheader("📋 Hasil Prediksi & Analisis")
st.metric(
    label="Skor Risiko Kegagalan Sistem",
    value=f"{hasil_simulasi[0]:.2f}"
)   # Tampilkan metrik utama skor risiko kegagalan

st.write("### Data Masukan yang Diproses (Sudah Teranonimisasi):")
st.dataframe(final_input_df)