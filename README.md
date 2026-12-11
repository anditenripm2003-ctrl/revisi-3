# Dashboard: Seleksi Fitur dengan GA dan SA pada SVM-RBF

Dashboard Streamlit untuk hasil eksperimen seleksi fitur wrapper (GA-SVM dan SA-SVM) dibandingkan dengan
SVM random search pada data UCI Sonar dan HCC Survival.

## Isi folder

```
app.py               # aplikasi Streamlit
ga_sa_svm.py         # algoritma (sama dengan notebook): data, fitness, RS, GA, SA, evaluasi uji
requirements.txt     # paket yang dibutuhkan
.streamlit/config.toml
data/                # sonar.all-data, hcc-data.txt (UCI, CC BY 4.0)
hasil/               # hasil eksperimen dari notebook (CSV)
```

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru, lalu unggah **seluruh isi folder ini** (termasuk folder `data/`, `hasil/`
   dan `.streamlit/`).
2. Buka https://share.streamlit.io, masuk dengan akun GitHub, pilih **Create app**.
3. Pilih repository dan branch, isi **Main file path** dengan `app.py`, lalu **Deploy**.
4. Tunggu beberapa menit sampai paket dari `requirements.txt` selesai dipasang.

## Halaman dashboard

Menu utama berbentuk tab di bagian atas; dataset dan metode yang ditampilkan dipilih di sidebar.

- **Ringkasan**: KPI utama, kartu hasil tiap metode (rata-rata ± sd 5 seed), akurasi CV vs uji, dan trade-off
  akurasi CV terhadap jumlah fitur tiap run.
- **Konvergensi**: akurasi CV terbaik terhadap jumlah evaluasi (rata-rata dan rentang 5 seed; garis tiap seed opsional).
- **Model terbaik**: confusion matrix data uji model akhir tiap metode, C dan γ, fitur terpilih, fitur inti
  (dipilih ≥ 4 dari 5 seed), dan fitur inti yang dipilih GA-SVM dan SA-SVM sekaligus.
- **Hyperparameter**: parameter yang diuji, nilai terbaik, dan akurasi CV dengan parameter terbaik.
- **Coba sendiri**: menjalankan satu run dengan parameter pilihan.
- **Tentang metode**: alur penelitian dan ilustrasi perhitungan SVM, GA-SVM dan SA-SVM dengan angka sungguhan;
  parameter ilustrasi bisa diubah.

Tema: semi-gelap dengan gradasi oranye (`.streamlit/config.toml` + CSS di `app.py`), font Inter.
Catatan: di file `hasil/`, metode pembanding tercatat sebagai "M1 Random search"; di dashboard ditampilkan sebagai SVM.
