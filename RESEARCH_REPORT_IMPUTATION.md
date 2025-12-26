# Laporan Penelitian: Komparasi Algoritma Imputasi pada Data Medis Sparse

## 1. Pendahuluan
Penelitian ini bertujuan untuk mengevaluasi efektivitas tiga teknik imputasi data (Median, KNN, dan MICE) dalam menangani nilai yang hilang pada dataset diabetes, serta dampaknya terhadap performa model klasifikasi machine learning.

## 2. Metodologi Eksperimen
- **Dataset**: Pima Indians Diabetes Dataset.
- **Preprocessing**: Menangani nilai 0 pada fitur metabolisme (Insulin, Glucose, dll) sebagai *Missing Values*.
- **Algoritma Imputasi**:
  1. **Median**: Mengisi nilai kosong dengan nilai tengah fitur tersebut.
  2. **KNN (K-Nearest Neighbors)**: Mengisi nilai berdasarkan kemiripan dengan tetangga terdekat (k=5).
  3. **MICE (Multivariate Imputation by Chained Equations)**: Teknik iteratif yang memprediksi nilai hilang menggunakan variabel lain.
- **Model Evaluasi**: Random Forest Classifier (n_estimators=100, random_state=42).
- **Split Data**: 70% Training, 30% Testing.

## 3. Hasil Eksperimen

| Metrik       | Median Imputation | KNN Imputation | MICE Imputation |
|--------------|-------------------|----------------|-----------------|
| **Accuracy** | 0.7489            | 0.7359         | **0.7532**      |
| **F1-Score** | 0.6027            | 0.5850         | **0.6069**      |
| **ROC-AUC**  | 0.8174            | 0.8220         | **0.8284**      |

## 4. Analisis dan Temuan
1. **Performa Terbaik**: Algoritma **MICE** memberikan hasil terbaik di semua metrik. Hal ini menunjukkan bahwa mempertimbangkan hubungan antar-variabel (multivariat) lebih efektif daripada pendekatan univariat (Median).
2. **KNN vs Median**: Pada eksperimen ini, KNN memberikan akurasi yang sedikit lebih rendah daripada Median, namun memiliki skor AUC yang lebih tinggi. Ini menunjukkan KNN mungkin lebih baik dalam menangani probabilitas klasifikasi meskipun klasifikasi langsungnya tergeser.
3. **Optimasi Data Medis**: Penggunaan MICE meningkatkan akurasi sekitar **0.43%** dibandingkan Median sederhana. Meskipun terlihat kecil, dalam konteks medis, peningkatan ini berkontribusi pada reliabilitas diagnosis sistem otomatis.

## 5. Kesimpulan untuk Penelitian TI
Implementasi **Iterative Imputer (MICE)** sangat direkomendasikan dalam *data preprocessing pipeline* untuk aplikasi kesehatan digital. Penelitian selanjutnya dapat mengeksplorasi penggunaan **Deep Learning-based Imputation (seperti GAIN atau Autoencoders)** untuk melampaui hasil algoritma statistik tradisional.

---
*Laporan ini dihasilkan secara otomatis sebagai bagian dari Studi Komparasi IT.*
