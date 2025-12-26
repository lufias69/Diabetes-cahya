# Rencana Penulisan Komprehensif: Bab 4 Hasil dan Pembahasan

Rencana ini disusun untuk memandu penulisan karya ilmiah Anda berdasarkan hasil eksperimen imputasi data diabetes.

## Struktur Bab 4: Hasil dan Pembahasan

### 4.1 Deskripsi Objek Penelitian
- Menyajikan profil dataset (Pima Indians Diabetes).
- Menjelaskan kondisi awal data (terdapat banyak nilai nol pada fitur-fitur vital).
- **Aset**: Tabel ringkasan dari `ANALISIS_EDA.md`.

### 4.2 Hasil Analisis Data Eksploratif (EDA)
- **4.2.1 Analisis Univariat**: Distribusi variabel normal vs non-normal.
- **4.2.2 Analisis Korelasi**: Hubungan antara Glucose/BMI dengan Outcome.
- **4.2.3 Identifikasi Outlier**: Sebaran data ekstrim pada Insulin dan Pedigree Function.
- **Aset**: `plots/deep_eda/outliers_boxplot.png` dan `plots/deep_eda/feature_importance.png`.

### 4.3 Hasil Eksperimen Imputasi Data
- **4.3.1 Komparasi Statistik Deskriptif**: Bagaimana nilai rata-rata dan standar deviasi berubah setelah imputasi.
- **4.3.2 Performa Model Klasifikasi**: Menyajikan tabel akurasi, F1-Score, dan ROC-AUC dari Median, KNN, MICE, dan MissForest.
- **Aset**: Tabel dari `RESEARCH_REPORT_ADVANCED.md` dan `plots/report_figures/fig3_performance_heatmap.png`.

### 4.4 Pembahasan (Discussion)
- **4.4.1 Efektivitas Algoritma Iteratif**: Mengapa MICE dan MissForest lebih unggul daripada Median (kemampuan menangkap pola multivariat).
- **4.4.2 Visualisasi Curve (ROC & PR)**: Penjelasan mengenai stabilitas model dalam mendeteksi kelas positif (diabetik).
- **4.4.3 Implikasi pada Teknologi Informasi Kesehatan**: Bagaimana hasil ini dapat diimplementasikan dalam sistem pendukung keputusan klinis (CDSS) yang reliabel.
- **Aset**: `plots/report_figures/fig2_performance_curves.png`.

### 4.5 Keterbatasan Penelitian
- Menjelaskan batasan dataset (misal: jumlah sampel atau fitur yang terbatas).
- Diskusi mengenai komputasi (MissForest lebih lambat namun lebih akurat).

---

## Langkah Selanjutnya (Timeline)
1. **Penyusunan Draf**: Menggabungkan konten dari `ANALISIS_EDA.md` dan `RESEARCH_REPORT_ADVANCED.md` ke dalam struktur di atas.
2. **Review Narasi**: Memastikan transisi antar sub-bab mengalir secara akademis.
3. **Finalisasi Figur**: Memastikan semua referensi gambar di Bab 4 sesuai dengan file di folder `plots/report_figures/`.
