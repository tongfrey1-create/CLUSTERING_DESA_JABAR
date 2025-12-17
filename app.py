import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Dashboard Kemandirian Desa Jabar",
    page_icon="🏘️",
    layout="wide"
)

# --- FUNGSI LOAD DATA & MODEL ---
@st.cache_data
def load_data():
    # Load data hasil cleaning sebelumnya
    df = pd.read_csv('hasil_clustering_desa_fixed.csv')
    return df

@st.cache_resource
def train_model(df):
    # Kita perlu melatih ulang model sebentar agar fitur 'Prediksi' bekerja real-time
    # Fitur yang digunakan
    features = ['skor_simpan_pinjam', 'skor_sinyal', 
                'jumlah_alat_teknologi_tepat_guna_perikanan', 
                'jumlah_alat_teknologi_tepat_guna_peternakan', 
                'skor_kesehatan']
    
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means dengan 3 Cluster (sesuai analisis kita)
    model = KMeans(n_clusters=3, random_state=42)
    model.fit(X_scaled)
    
    return model, scaler, features

# Load
try:
    df = load_data()
    model, scaler, feature_cols = train_model(df)
    
    # Mapping Nama Cluster (Berdasarkan analisis sebelumnya)
    # Catatan: Label 0, 1, 2 bisa tertukar jika ditrain ulang, 
    # tapi di sini kita pakai mapping statis untuk demo.
    cluster_names = {
        0: "Desa Digital Konsumtif (Mayoritas)",
        1: "Desa Maju Sejahtera (Fasilitas Lengkap)",
        2: "Desa Pedalaman Produktif (Sentra Tani/Ikan)"
    }
    df['label_cluster'] = df['cluster'].map(cluster_names)
    
except FileNotFoundError:
    st.error("File 'hasil_clustering_desa_fixed.csv' tidak ditemukan. Pastikan file ada di folder yang sama.")
    st.stop()

# --- SIDEBAR (INPUT & FILTER) ---
st.sidebar.title("🎛️ Simulasi Desa Baru")
st.sidebar.write("Masukkan data desa untuk memprediksi clusternya:")

input_simpan = st.sidebar.selectbox("Ada Simpan Pinjam (BUMDes)?", ["TIDAK ADA", "ADA"])
input_sinyal = st.sidebar.selectbox("Kualitas Sinyal", ["TIDAK ADA SINYAL", "SINYAL LEMAH", "SINYAL KUAT"])
input_ikan = st.sidebar.number_input("Jml Alat Perikanan", 0, 1000, 5)
input_ternak = st.sidebar.number_input("Jml Alat Peternakan", 0, 1000, 5)
input_sehat = st.sidebar.slider("Skor Akses Kesehatan (Kabupaten)", 1.0, 5.0, 4.0)

# Konversi input ke format numerik
val_simpan = 1 if input_simpan == "ADA" else 0
val_sinyal = 3 if input_sinyal == "SINYAL KUAT" else (2 if input_sinyal == "SINYAL LEMAH" else 1)

# Tombol Prediksi
if st.sidebar.button("Prediksi Cluster Desa"):
    input_data = [[val_simpan, val_sinyal, input_ikan, input_ternak, input_sehat]]
    input_scaled = scaler.transform(input_data)
    pred_cluster = model.predict(input_scaled)[0]
    pred_label = cluster_names.get(pred_cluster, f"Cluster {pred_cluster}")
    
    st.sidebar.success(f"Hasil: **{pred_label}**")
    if pred_cluster == 2:
        st.sidebar.info("💡 Rekomendasi: Fokus pada perbaikan infrastruktur digital (internet).")
    elif pred_cluster == 0:
        st.sidebar.info("💡 Rekomendasi: Dorong bantuan alat produksi untuk meningkatkan ekonomi.")
    else:
        st.sidebar.info("💡 Rekomendasi: Pertahankan kualitas layanan, fokus ke inovasi digital.")

# --- HALAMAN UTAMA ---
st.title("🏘️ Dashboard Analisis Klasterisasi Desa Jawa Barat")
st.markdown("Aplikasi ini menggunakan **Machine Learning (K-Means)** untuk mengelompokkan desa berdasarkan potensi ekonomi dan infrastruktur.")

# 1. METRICS ROW
col1, col2, col3 = st.columns(3)
col1.metric("Total Desa Dianalisis", f"{len(df):,}")
col2.metric("Rata-rata Alat Perikanan", f"{df['jumlah_alat_teknologi_tepat_guna_perikanan'].mean():.1f} Unit")
col3.metric("Rata-rata Skor Kesehatan", f"{df['skor_kesehatan'].mean():.2f}")

st.divider()

# 2. VISUALISASI UTAMA
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("🗺️ Sebaran Karakteristik Desa")
    # Scatter Plot Interaktif menggunakan Plotly
    # Kita pakai Alat Perikanan vs Sinyal sebagai sumbu (bisa diganti)
    fig_scatter = px.scatter(
        df, 
        x="jumlah_alat_teknologi_tepat_guna_perikanan", 
        y="skor_kesehatan",
        color="label_cluster",
        size="skor_sinyal",
        hover_data=["bps_nama_desa_kelurahan", "bps_nama_kabupaten_kota"],
        title="Hubungan Alat Produksi vs Akses Kesehatan (Warna = Cluster)",
        labels={"jumlah_alat_teknologi_tepat_guna_perikanan": "Jml Alat Perikanan", "skor_kesehatan": "Akses Kesehatan"}
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_right:
    st.subheader("📊 Proporsi Cluster")
    cluster_counts = df['label_cluster'].value_counts().reset_index()
    cluster_counts.columns = ['Cluster', 'Jumlah']
    
    fig_pie = px.pie(cluster_counts, values='Jumlah', names='Cluster', hole=0.4)
    fig_pie.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
    st.plotly_chart(fig_pie, use_container_width=True)

# 3. PROFILING CLUSTER (Radar Chart / Bar Chart)
st.subheader("📈 Profil Rata-rata per Cluster")
avg_stats = df.groupby('label_cluster')[feature_cols].mean().reset_index()

# Agar grafik lebih mudah dibaca, kita normalisasi data untuk visualisasi saja
avg_melted = avg_stats.melt(id_vars='label_cluster', var_name='Fitur', value_name='Nilai Rata-rata')

fig_bar = px.bar(
    avg_melted, 
    x='Fitur', 
    y='Nilai Rata-rata', 
    color='label_cluster', 
    barmode='group',
    title="Perbandingan Fitur Antar Cluster"
)
st.plotly_chart(fig_bar, use_container_width=True)

# 4. DATA TABLE
with st.expander("📂 Lihat Data Mentah"):
    search_term = st.text_input("Cari Nama Desa / Kabupaten:", "")
    
    if search_term:
        filtered_df = df[df['bps_nama_desa_kelurahan'].str.contains(search_term, case=False) | 
                         df['bps_nama_kabupaten_kota'].str.contains(search_term, case=False)]
    else:
        filtered_df = df
        
    st.dataframe(filtered_df[['bps_nama_desa_kelurahan', 'bps_nama_kabupaten_kota', 'label_cluster'] + feature_cols])