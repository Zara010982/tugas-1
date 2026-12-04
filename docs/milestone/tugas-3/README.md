# Tugas 3 — Analisis Lanjutan, Evaluasi, dan Penilaian Risiko

Proyek Big Data Kelompok 3 menggunakan dataset PRDECT-ID untuk menganalisis hubungan harga, rating pelanggan, dan kategori produk terhadap performa penjualan.

## File Tugas 3
- `src/pipeline.py`: kode pemodelan dan evaluasi regresi.
- `tables/06_tuning_validation.csv` sampai `tables/10_permutation_importance.csv`: tabel evaluasi model.
- `figures/07_permutation_importance.png` dan `figures/08_aktual_vs_prediksi.png`: visualisasi model.
- `results/hasil_analisis.json`: ringkasan hasil analisis.
- `output/`: laporan Tugas 3 dalam Word dan PDF.

## Metode
Analisis menggunakan baseline DummyRegressor dan regresi Ridge. Evaluasi dilakukan menggunakan MAE, RMSE, dan R², disertai analisis risiko serta keterbatasan model.

## Reproduksibilitas
Untuk menjalankan analisis, ikuti petunjuk pada README utama repository dan gunakan dataset asli PRDECT-ID.

Tag release: `tugas-3`.
