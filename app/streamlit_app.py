"""
Streamlit Web Interface
"""

import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "api"))

try:
    from main import TicketPredictor
except ImportError:
    st.error("Error importing API backend. Please ensure the project structure is correct.")
    st.stop()

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="Intelligent Ticket Routing",
    page_icon="🎫",
    layout="wide"
)

# ============================================================
# CACHE PREDICTOR
# ============================================================
@st.cache_resource
def load_predictor():
    return TicketPredictor()

try:
    predictor = load_predictor()
except Exception as e:
    st.warning("Model belum dilatih atau file model tidak ditemukan. Pastikan Anda telah menjalankan `scripts/train_models.py` terlebih dahulu.")
    st.stop()

# ============================================================
# MAIN APP
# ============================================================
st.markdown("# 🎫 Intelligent Ticket Routing System")
st.markdown("#### Automated ticket classification & routing dengan Machine Learning")

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Navigation")
    page = st.radio("Select page:", [
        "🏠 Home",
        "📋 Single Prediction",
        "ℹ️ About"
    ])

# ============================================================
# HOME PAGE
# ============================================================
if page == "🏠 Home":
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Features
        - ✅ **Automatic Routing**: Assign ke department tepat
        - ✅ **Priority Prediction**: Determine urgency
        - ✅ **Type Classification**: Categorize ticket type
        - ✅ **Tag Prediction**: Multi-label tagging recommendation
        - ✅ **Multilingual**: Support EN, DE, & ID (Bahasa Indonesia)
        """)
    
    with col2:
        st.markdown("""
        ### Cara Penggunaan
        1. Buka menu **Single Prediction** di sidebar
        2. Masukkan Subject (Judul) dan Body (Isi) tiket
        3. Klik tombol 'Predict'
        4. Sistem akan secara otomatis mengkategorikan tiket Anda.
        """)

# ============================================================
# SINGLE PREDICTION PAGE
# ============================================================
elif page == "📋 Single Prediction":
    st.markdown("### Masukkan Detail Tiket Baru")
    
    with st.form("prediction_form"):
        subject = st.text_input("Ticket Subject", placeholder="Misal: Sistem Database Offline")
        body = st.text_area("Ticket Body", placeholder="Deskripsi lengkap mengenai masalah yang terjadi...", height=150)
        language = st.selectbox("Language (Opsional)", ["Auto-detect", "en", "de", "id"])
        
        submit_button = st.form_submit_button("Predict")
        
    if submit_button:
        if len(body.strip()) < 10:
            st.error("Ticket body terlalu pendek! Mohon berikan deskripsi yang lebih detail.")
        else:
            lang_param = None if language == "Auto-detect" else language
            
            with st.spinner("Menganalisis tiket..."):
                try:
                    result = predictor.predict(subject=subject, body=body, language=lang_param)
                    
                    st.success("Analisis Selesai!")
                    
                    c1, c2, c3, c4 = st.columns(4)
                    
                    with c1:
                        st.metric("Priority", result["priority"]["class"], f"{result['priority']['confidence']:.0%} conf")
                    with c2:
                        st.metric("Queue", result["queue"]["class"], f"{result['queue']['confidence']:.0%} conf")
                    with c3:
                        st.metric("Type", result["type"]["class"], f"{result['type']['confidence']:.0%} conf")
                    with c4:
                        st.metric("SLA", result["sla"])
                    
                    # Tampilkan tags dengan gaya badge
                    st.markdown("#### 🏷️ Recommended Tags:")
                    if result['tags']:
                        tags_html = " ".join([f"<span style='background-color:#4CAF50; color:white; padding:4px 8px; border-radius:4px; margin-right:5px;'>#{tag}</span>" for tag in result['tags']])
                        st.markdown(tags_html, unsafe_allow_html=True)
                    else:
                        st.write("- Tidak ada tag yang direkomendasikan")
                        
                    with st.expander("Lihat Raw JSON Response"):
                        st.json(result)
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat melakukan prediksi: {str(e)}")

# ============================================================
# ABOUT PAGE
# ============================================================
elif page == "ℹ️ About":
    st.markdown("### Tentang Proyek Ini")
    st.markdown("""
    Sistem cerdas ini dibangun menggunakan *Deep Learning* (Sentence-Transformers) untuk secara otomatis menganalisis teks tiket dukungan IT dalam lebih dari 50 bahasa dan memprediksi:
    - **Tipe tiket** (Incident, Request, dsb)
    - **Antrean (Queue)** yang paling cocok (Departemen/Tim)
    - **Prioritas** (High, Medium, Low)
    - **Rekomendasi Tag**
    
    Proyek ini dibangun sebagai solusi tingkat produksi (*Production-grade*) untuk mempercepat waktu penanganan tiket (SLA) dan meminimalisir intervensi manual dalam *routing*.
    """)
