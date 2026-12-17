# Dokumentasi Alur & Kegunaan Program — Lumpy Skin Disease Detection System

## 1. Kegunaan Program

Program ini adalah **sistem deteksi penyakit Lumpy Skin Disease (LSD) pada sapi berbasis Deep Learning dan Web**, yang dilengkapi fitur **pelacakan riwayat foto serta progres kesembuhan sapi** dari waktu ke waktu.

### Manfaat Utama
1. **Deteksi Dini Secara Visual**: Mengklasifikasikan foto kulit sapi ke dalam dua kategori: `lumpy_skin` (terindikasi LSD) atau `normal_skin` (kulit sehat/normal) beserta nilai probabilitas (*confidence*).
2. **Perbandingan Multi-Model AI**: Pengguna dapat memilih tiga arsitektur CNN yang sudah dilatih:
   - **EfficientNetB0** *(Model Utama — paling seimbang, akurasi uji 87.38%, ROC-AUC 0.9615)*
   - **ResNet50V2** *(Akurasi uji 86.41%, ROC-AUC 0.9351)*
   - **MobileNetV2** *(Model ultra-ringan, akurasi uji 82.52%, ROC-AUC 0.9286)*
3. **Pemantauan Progres Kesembuhan Sapi (Database Neon PostgreSQL)**:
   - Setiap sapi dapat didaftarkan dengan profil tersendiri (`cows`).
   - Foto pemeriksaan dari hari ke hari disimpan ke database (`inspections`) beserta tanggal, catatan kondisi, dan hasil prediksi AI.
   - Ketika foto baru diunggah di lain hari untuk sapi yang sama, sistem otomatis membandingkan kondisi terbaru dengan pemeriksaan sebelumnya untuk menentukan apakah sapi **sudah sembuh**, **membaik**, **masih terkena Lumpy Skin**, atau **memburuk**.

---

## 2. Struktur Proyek

```text
c:/Lumpy_Skin_Images_Dataset_v2/
├── Lumpy_Skin/                     # Dataset mentah citra sapi positif LSD
├── Normal_Skin/                    # Dataset mentah citra sapi normal/sehat
├── dataset_split/                  # Hasil pemisahan & augmentasi (train, val, test)
├── models/                         # Bobot model (.keras), metrik JSON, dan grafik evaluasi (.png)
│   ├── efficientnetb0_lumpy_best.keras
│   ├── mobilenetv2_lumpy_best.keras
│   ├── resnet50v2_lumpy_best.keras
│   ├── class_indices.json
│   └── model_comparison_benchmark.json
├── templates/
│   └── index.html                  # Antarmuka Web Dashboard & Riwayat Progres Sapi
├── 01_split_and_augment.py         # Tahap 1: Data Splitting & Offline Augmentation
├── 02_train_comparison_models.py   # Tahap 2: Pelatihan Model Transfer Learning & Fine-Tuning
├── 03_evaluate_test.py             # Tahap 3: Evaluasi Model pada Test Set Murni
├── database.py                     # Konfigurasi koneksi & model tabel Neon PostgreSQL (SQLAlchemy)
├── app.py                          # Backend Web API (FastAPI + Inferensi + Tracking Progres)
├── .env                            # Menyimpan DATABASE_URL Neon PostgreSQL (tidak di-push ke Git)
├── Dockerfile                      # Konfigurasi container untuk deployment (port 7860)
├── requirements.txt                # Daftar dependensi Python
└── DOKUMENTASI_ALUR_PROGRAM.md     # Dokumentasi ini
```

---

## 3. Alur Kerja Program (End-to-End)

### A. Alur Pelatihan & Evaluasi Model (Pipeline Riset)

```mermaid
flowchart TD
    A["Dataset Mentah (Lumpy_Skin & Normal_Skin)"] --> B["01_split_and_augment.py<br/>Stratified Split 80% Train / 10% Val / 10% Test"]
    B --> C["Offline Augmentation (Khusus Train kelas Lumpy Skin)<br/>hingga rasio kelas 1:1"]
    B --> D["Validation & Test Set<br/>(100% Citra Asli, Bebas Data Leakage)"]
    C --> E["02_train_comparison_models.py<br/>Two-Stage Transfer Learning"]
    D --> E
    E --> F["Model Terbaik (.keras) di folder models/"]
    F --> G["03_evaluate_test.py<br/>Evaluasi Test Set Murni & Benchmark JSON"]
    G --> H["Siap dipakai oleh app.py"]
```

1. **Tahap 1 — Pembagian & Augmentasi Data (`01_split_and_augment.py`)**
   - Membagi dataset mentah terlebih dahulu menjadi **80% Train**, **10% Validation**, dan **10% Test** (`seed=42`) agar tidak terjadi *data leakage*.
   - Melakukan *offline augmentation* (rotasi, flip, brightness/contrast/color jitter, random crop) **hanya pada kelas minoritas (`lumpy_skin`) di subset Train** sampai jumlahnya seimbang 1:1 dengan `normal_skin`.

2. **Tahap 2 — Pelatihan Model (`02_train_comparison_models.py`)**
   - Melatih `EfficientNetB0`, `MobileNetV2`, dan `ResNet50V2` menggunakan *Transfer Learning* ImageNet dalam 2 tahap:
     - **Tahap 1 (Feature Extraction)**: Backbone dibekukan, hanya melatih layer klasifikasi atas (`LR = 1e-3`).
     - **Tahap 2 (Fine-Tuning)**: Membuka 30 layer konvolusi teratas dengan `BatchNormalization` tetap beku (`LR = 1e-5`).
   - Dilengkapi `ModelCheckpoint`, `EarlyStopping`, dan `ReduceLROnPlateau`.

3. **Tahap 3 — Evaluasi Uji (`03_evaluate_test.py`)**
   - Menguji seluruh model pada *Test Set* murni (103 citra) untuk menghasilkan metrik Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, dan latensi inferensi.

---

### B. Alur Aplikasi Web & Pelacakan Progres (`app.py` + `database.py`)

```mermaid
flowchart LR
    U["Pengguna (Browser)"] -->|"1. Pilih Profil Sapi / Buat Baru + Pilih Model + Unggah Foto"| FE["Dashboard Web (templates/index.html)"]
    FE -->|"2. POST /predict (multipart/form-data)"| API["FastAPI Backend (app.py)"]
    API -->|"3. Resize 224x224 & Inferensi CNN"| AI["Model TensorFlow/Keras (In-Memory Cache)"]
    AI -->|"4. Probabilitas Lumpy vs Normal"| API
    API -->|"5. Kompres JPEG & Simpan Riwayat"| DB[("Neon PostgreSQL<br/>Tabel: cows & inspections")]
    DB -->|"6. Hitung Status Progres Kesembuhan"| API
    API -->|"7. Hasil Diagnosis + Timeline Progres"| FE
```

1. **Inisialisasi Server**: Saat `app.py` dijalankan, FastAPI otomatis memanggil `init_db()` untuk memastikan tabel `cows` dan `inspections` tersedia di Neon PostgreSQL, serta memuat model default `EfficientNetB0` ke memori (*in-memory singleton cache*).
2. **Input Pengguna di Web**:
   - Pengguna memilih profil sapi pada dropdown **Profil Sapi**:
     - **Daftarkan Sapi Baru** (mengisi nama sapi & kode tag opsional),
     - **Pilih Sapi Terdaftar** (untuk mengunggah foto lanjutan di hari berikutnya), atau
     - **Tanpa Simpan (Cek Cepat)** jika hanya ingin cek tanpa menyimpan ke database.
   - Pengguna memilih arsitektur model AI dan mengunggah foto kulit sapi.
3. **Inferensi & Penyimpanan**:
   - Gambar diubah ke RGB `224x224` untuk diprediksi oleh model AI.
   - Jika profil sapi dipilih/dibuat, foto asli dikompres ke JPEG (maks. sisi 800px) dan disimpan ke kolom `image_data` (`BYTEA`) pada tabel `inspections` di Neon PostgreSQL.
4. **Analisis Progres Kesembuhan (`compute_progress_summary`)**:
   - Sistem membandingkan pemeriksaan terbaru dengan pemeriksaan sebelumnya/awal:
     - **Sembuh / Normal**: Sebelumnya terdeteksi `lumpy_skin`, kini terdeteksi `normal_skin`.
     - **Masih Lumpy (Membaik)**: Masih `lumpy_skin`, namun probabilitas Lumpy turun ≥ 5%.
     - **Masih Terkena Lumpy Skin**: Masih `lumpy_skin` dengan probabilitas relatif stabil.
     - **Masih Lumpy (Memburuk)** / **Terdeteksi Lumpy Skin Baru**: Probabilitas Lumpy naik ≥ 5% atau berubah dari normal ke `lumpy_skin`.
     - **Normal / Sehat**: Pemeriksaan tetap `normal_skin`.
5. **Visualisasi Riwayat di Web**:
   - Bagian **Riwayat Foto & Progres Kesembuhan Sapi** menampilkan kartu setiap sapi, perbandingan berdampingan **Foto Pertama vs Foto Terbaru**, serta timeline kronologis lengkap beserta catatan dan tombol pratinjau foto penuh.

---

## 4. Ringkasan Endpoint API (`app.py`)

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/` | Menampilkan halaman dashboard web interaktif (`templates/index.html`). |
| `GET` | `/health` | Cek status layanan, kesiapan model, dan koneksi database Neon (`database_connected`). |
| `GET` | `/models` | Daftar model AI yang tersedia beserta metrik benchmark. |
| `POST` | `/predict` | Menjalankan klasifikasi gambar; opsional menyimpan foto & hasil ke profil sapi di Neon. |
| `GET` | `/api/cows` | Mengambil daftar seluruh sapi terdaftar beserta ringkasan progres terbaru. |
| `POST` | `/api/cows` | Mendaftarkan profil sapi baru. |
| `GET` | `/api/cows/{cow_id}` | Mengambil detail satu sapi beserta seluruh timeline pemeriksaan. |
| `DELETE` | `/api/cows/{cow_id}` | Menghapus profil sapi beserta seluruh riwayat fotonya. |
| `GET` | `/api/inspections/{id}/image` | Mengambil file gambar JPEG yang tersimpan di database Neon. |
| `DELETE` | `/api/inspections/{id}` | Menghapus satu riwayat pemeriksaan. |

---

## 5. Cara Menjalankan Program

### Menjalankan Secara Lokal
1. Pasang dependensi:
   ```powershell
   pip install -r requirements.txt
   ```
2. Pastikan file `.env` berisi `DATABASE_URL` koneksi Neon PostgreSQL Anda.
3. Jalankan server FastAPI:
   ```powershell
   python app.py
   ```
4. Buka browser dan akses:
   - **Aplikasi Web**: `http://127.0.0.1:8000`
   - **Dokumentasi API (Swagger)**: `http://127.0.0.1:8000/docs`

### Menjalankan dengan Docker / Hugging Face Spaces
Proyek ini sudah dilengkapi `Dockerfile` (berjalan di port `7860` / `$PORT`) dan `README.md` (`sdk: docker`). Saat deploy ke platform cloud, cukup tambahkan environment variable/secret `DATABASE_URL` dengan connection string Neon PostgreSQL Anda.
