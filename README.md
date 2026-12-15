Final Project Big Data – Kelompok 3

Judul Penelitian

Analisis Hubungan Harga, Rating Pelanggan, dan Kategori Produk terhadap Performa Penjualan Produk pada Platform Tokopedia di Indonesia.

Anggota Kelompok

- Azzahra Nur Salsabila (2410631250045)
- Tantia Rahma Wijaya (2410631250111)

Deskripsi Proyek

Proyek ini bertujuan untuk menganalisis hubungan harga, rating pelanggan, dan kategori produk terhadap performa penjualan menggunakan dataset PRDECT-ID. Tahapan penelitian meliputi pembersihan data, Exploratory Data Analysis (EDA), pemodelan Ridge Regression, evaluasi model, dan penyusunan artikel ilmiah.

Sumber Dataset

- Dataset: PRDECT-ID
- Sumber: https://data.mendeley.com/datasets/574v66hf2v/1
- DOI: 10.17632/574v66hf2v.1
- Lisensi dataset: CC BY 4.0

Struktur Repository

- data/: Dataset penelitian.
- src/: Kode Python.
- notebooks/: Notebook analisis.
- tables/: Tabel hasil pengolahan data.
- figures/: Visualisasi hasil analisis.
- results/: Hasil evaluasi model.
- docs/: Dokumentasi proyek.
- article/: Artikel jurnal final.
- output/: Laporan dan presentasi.
- requirements.txt: Dependensi Python.

Cara Menjalankan Proyek

1. Download repository.
2. Masukkan PRDECT-ID Dataset.csv ke folder data/raw/.
3. Instal dependensi dengan perintah "python -m pip install -r requirements.txt".
4. Jalankan analisis dengan perintah "python src/pipeline.py".
5. Periksa hasil pada folder tables, figures, dan results.

Hasil Penelitian

Penelitian menggunakan 5.400 ulasan yang menghasilkan 1.356 snapshot produk dari 29 kategori.

Hasil evaluasi Ridge Regression:

- MAE: 5.236,79
- RMSE: 13.272,16
- R²: 0,1134

Model Ridge memberikan hasil prediksi yang lebih baik dibandingkan baseline, meskipun kemampuan prediksinya masih terbatas.

Tahapan Release

- tugas-2: Kualitas data dan EDA.
- tugas-3: Pemodelan, evaluasi, dan penilaian risiko.
- final: Artikel ilmiah dan dokumentasi akhir proyek.

Status Reproduksibilitas

Pemeriksaan awal reproduksibilitas dilakukan oleh Tantia Rahma Wijaya menggunakan Visual Studio Code dengan Python versi 3.13.0. Hasil pemeriksaan file analisis menunjukkan kesesuaian jumlah data dan metrik evaluasi dengan hasil sebelumnya. Dokumentasi pemeriksaan tersedia pada folder "docs/bukti_uji/". Verifikasi eksekusi ulang pipeline secara menyeluruh masih perlu dilengkapi.
