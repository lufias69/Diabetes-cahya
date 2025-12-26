# Laporan Penelitian Lanjutan: Optimasi Imputasi Medis dengan MissForest

## 1. Pendahuluan
Penelitian tahap kedua ini mengeksplorasi teknik imputasi yang lebih kompleks, yaitu **MissForest** (Iterative Imputation dengan basis Random Forest Regressor), serta optimasi hyperparameter untuk algoritma KNN dan MICE.

## 2. Metodologi Lanjutan
- **Algoritma Baru**: 
  - **Optimized KNN**: Pencarian nilai `k` terbaik (hasil: k=9).
  - **MissForest (RF)**: Menggunakan model nonlinear (Random Forest) untuk memprediksi nilai hilang.
- **Model Klasifikasi**: Random Forest dan XGBoost (sebagai pembanding).

## 3. Hasil Perbandingan Komprehensif

| Algoritma            | Akurasi | F1-Score | ROC-AUC |
|----------------------|---------|----------|---------|
| Median (Baseline)    | 0.7489  | 0.6027   | 0.8174  |
| Optimized KNN (k=9)  | 0.7403  | 0.6104   | 0.8256  |
| MICE (Linear)        | **0.7532** | 0.6069 | 0.8284  |
| **MissForest (RF)**  | 0.7229  | 0.5676   | **0.8316** |

## 4. Analisis Mendalam
1.  **Stabilitas vs Presisi**: Meskipun **MICE** memberikan akurasi tertinggi, **MissForest** memberikan skor **ROC-AUC tertinggi (0.8316)**. Ini menunjukkan bahwa MissForest lebih baik dalam menangani pemisahan probabilitas antara kelas 0 dan 1, yang sangat krusial dalam klasifikasi medis yang sensitif.
2.  **Optimasi KNN**: Meningkatkan nilai `k` dari 5 ke 9 memberikan stabilitas lebih baik pada metrik F1-Score.
3.  **XGBoost Insight**: Penggunaan model yang sangat kompleks seperti XGBoost pada dataset kecil ini (dengan MissForest) tidak memberikan peningkatan yang diharapkan, menunjukkan adanya potensi *overfitting*.

## 5. Rekomendasi Akhir Penelitian TI
- Untuk sistem yang mengutamakan akurasi prediksi mentah, **MICE** adalah pilihan terbaik dan efisien.
- Untuk penelitian yang memerlukan model klasifikasi yang "robust" (tahan terhadap variasi data), **MissForest** adalah teknik imputasi paling canggih yang terbukti memberikan pemisahan kelas (AUC) terbaik.

---
*Penelitian ini telah mencapai batas optimasi pada dataset statis ini. Langkah selanjutnya dapat berupa penambahan fitur baru (feature engineering) atau penggunaan Deep Learning.*
