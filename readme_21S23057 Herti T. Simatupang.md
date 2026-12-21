# UAS Sains Data dan Pembelajaran Mesin 2026/2027 - Prediksi Churn Pelanggan Telekomunikasi

**Jalur B - Digital/Jasa.** Nama: _(isi)_ | NIM: _(isi)_ | Kelas: _(isi)_

## Masalah
Memprediksi pelanggan yang berisiko churn dari atribut layanan/tagihan dan menerjemahkan skor menjadi keputusan retensi (siapa dihubungi, siapa ditawari kontrak, kapasitas tim) secara menguntungkan dan adil.

## Data
IBM *Telco Customer Churn* (7.043 pelanggan, churn 26,5%) - https://github.com/IBM/telco-customer-churn-on-icp4d (Apache-2.0), diakses 20 Des 2026. Diunduh otomatis oleh `src/preprocessing.py`. Tanpa data pribadi; `customerID` dan `gender` tidak dipakai sebagai fitur. Kamus: `docs/data_dictionary.md`.

## Metode
Split stratified 70/15/15 (seed 42), preprocessing di-fit pada train. Model: Logistic Regression, Gradient Boosting (baseline), MLP/ANN, DL-1 Entity-Embedding MLP, DL-2 Autoencoder+classifier (PyTorch). 16 eksperimen (E1-E16), 5-fold CV, komponen NN manual (NumPy), audit kelompok, simulasi bisnis, threat model.

## Ringkasan Eksperimen (E1-E16)
Total 16 eksperimen dinamis dilakukan dengan perubahan kode/parameter aktual dan dicatat di `experiments/experiment_log.csv` (hasil buruk tetap dilaporkan). Temuan inti:
- **Preprocessing & fitur (E1-E3):** Imputasi median dan standardisasi dipertahankan (tanpa scaling, konvergensi MLP ~2x lebih lambat dan varians antar-seed ~3x lebih besar); fitur rekayasa bersifat redundan dan mempercepat *overfitting*.
- **Arsitektur, hyperparameter, & regularisasi (E4-E11):** Kapasitas jaringan besar (`256-128-64-32`), *learning rate* tinggi (`1e-2`), dan *batch* kecil/epoch berlebih memperparah *overfitting*. *Dropout* (0,3) dan *early stopping* efektif menurunkan *gap* train-validation. Tidak ada model *deep learning* yang mengungguli Logistic Regression secara signifikan.
- **Evaluasi, interpretasi, & *math-in-code* (E12-E16):** Threshold berbasis biaya/kapasitas mengungguli threshold 0,5; 5-fold CV mengonfirmasi stabilitas urutan model; *permutation importance* konsisten antarmodel (Spearman 0,85-0,93); hitungan manual NumPy cocok dengan PyTorch hingga presisi `float32`/`float64` (~`1e-8`).

## Hasil ringkas (test, n=1.057)
| Model | ROC-AUC | PR-AUC |
|---|---|---|
| LogReg (terpilih) | 0,850 | 0,644 |
| GradBoost | 0,853 | 0,668 |
| MLP awal / tuned | 0,841 / 0,848 | 0,632 / 0,640 |
| DL-1 EmbMLP | 0,844 | 0,632 |
| DL-2 AE-classifier | 0,850 | 0,645 |

CI 95% saling tumpang-tindih (+/-0,022); tidak ada keunggulan signifikan deep learning -> dipilih model paling sederhana. Detail: `report/Laporan_UAS_SDPM.pdf`.

## Struktur
`notebooks/uas_sdpm.ipynb` (utama, mandiri untuk Colab) | `src/` (preprocessing, models, training, evaluation, experiments, math_in_code, final_eval, run_all) | `experiments/experiment_log.csv` | `outputs/{figures,metrics,models}` | `dashboard/` | `report/` | `presentation/` | `docs/` | `tools/` (pembangun laporan/notebook/dashboard).

## Menjalankan
Lihat `docs/technical_docs.md`. Singkatnya: `pip install -r requirements.txt`, lalu `python src/run_all.py && python src/final_eval.py` atau jalankan notebook.

## Keterbatasan
Data snapshot publik (risiko leakage temporal -> performa optimistis); nilai uang hanya simulasi; performa lebih rendah pada pelanggan lansia (AUC 0,78 vs 0,85); bukan bukti kausal.

## Penggunaan AI
Generative AI hanya digunakan dalam batas yang diperbolehkan sesuai Bagian 14 panduan UAS, yaitu untuk *brainstorming* awal, penyusunan kerangka, dan perapian bahasa dokumentasi/laporan. Seluruh kode inti, eksekusi eksperimen, perhitungan matematis, pemilihan model, evaluasi, dan interpretasi dilakukan secara mandiri.