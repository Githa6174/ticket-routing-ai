# 🎫 Intelligent Ticket Routing AI

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-brightgreen.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)

Aplikasi **Machine Learning end-to-end** untuk mengotomatisasi penyortiran tiket *Customer Support*. Sistem ini menggunakan kombinasi *Deep Learning Embeddings* dan *Gradient Boosting* untuk membaca teks keluhan pelanggan dan secara instan memprediksi Prioritas, Antrean (Departemen), Tipe Insiden, serta Tag Spesifik.

---

## ✨ Fitur Utama

- 🌍 **Multilingual Support**: Mampu memahami dan memproses tiket dalam bahasa Inggris dan Jerman dengan cerdas (didukung oleh arsitektur SentenceTransformer multilingual).
- ⚡ **Prediksi Instan 4-in-1**:
  - **Priority Level** (High, Medium, Low)
  - **Queue Routing** (Technical Support, Billing, Customer Service, dll)
  - **Ticket Type** (Incident, Request, Problem, Change)
  - **Specific Tags** (Multi-label classification untuk tag spesifik)
- 📊 **Arsitektur Akurasi Maksimal**: Menggabungkan fitur ekstraksi metadata khusus (seperti deteksi kata *urgency*) dengan *dense semantic embeddings*.
- 🐳 **Microservices & Docker Ready**: Infrastruktur API dan antarmuka web (UI) dipisah secara rapi untuk skalabilitas kelas industri.

---

## 🧠 Arsitektur Machine Learning

Sistem ini tidak menggunakan pendekatan *keyword-matching* tradisional. Ia benar-benar memahami "konteks" dari keluhan pelanggan menggunakan *pipeline* berikut:

1. **Text Preprocessing**: Pembersihan HTML, spesial karakter, dan deteksi bahasa otomatis (`langdetect`).
2. **Deep Feature Extraction**: Mengubah teks keluhan menjadi 384-dimensi *semantic vector* menggunakan model HuggingFace `paraphrase-multilingual-MiniLM-L12-v2`.
3. **Metadata Feature Engineering**: Mengekstrak 18 fitur tambahan (panjang teks, *urgency keywords density*, rasio tanda baca, dll).
4. **Classification Engine**: Model **LightGBM** (dengan *hyperparameter tuning* ekstensif) menerima input 402-dimensi untuk menghasilkan tebakan presisi tinggi.

---

## 🚀 Cara Menjalankan Aplikasi

Aplikasi ini sudah dipersiapkan menggunakan **Docker Compose** agar bisa langsung dijalankan di komputer manapun tanpa perlu instalasi *library* manual.

### Prasyarat
- Pastikan [Docker](https://www.docker.com/products/docker-desktop) dan Docker Compose sudah terinstal.

### Langkah-langkah
1. *Clone* repositori ini:
   ```bash
   git clone https://github.com/username-anda/ticket-routing-ai.git
   cd ticket-routing-ai
   ```

2. Jalankan perintah ajaib Docker:
   ```bash
   docker-compose up -d --build
   ```

3. Akses aplikasi:
   - **Antarmuka Web (UI)**: Buka browser di `http://localhost:8501`
   - **Backend API Docs**: Buka browser di `http://localhost:8000/docs`

> *Catatan: Jika Anda tidak ingin menggunakan Docker, Anda juga bisa menjalankannya menggunakan Python standar dengan menginstal `pip install -r requirements.txt` lalu jalankan `streamlit run app/streamlit_app.py`.*

---

## 📂 Struktur Repositori

```text
├── api/                   # FastAPI Backend (Predictor Engine)
├── app/                   # Streamlit Frontend UI
├── models/                # File pre-trained LightGBM & Encoder
├── scripts/               # Script untuk training & feature extraction
├── src/                   # Source code utama (konfigurasi & pemrosesan)
├── docker-compose.yml     # Konfigurasi container Microservices
├── Dockerfile.api         # Resep container API
├── Dockerfile.ui          # Resep container Frontend
└── requirements.txt       # Dependencies aplikasi
```

---
*Proyek ini dikembangkan sebagai bagian dari pemenuhan Tugas/Ujian Praktikum Machine Learning.*
