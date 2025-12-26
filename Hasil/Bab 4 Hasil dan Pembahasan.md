# Bab 4: Hasil dan Pembahasan

## 4.1 Deskripsi Objek Penelitian
Penelitian ini menggunakan dataset **Pima Indians Diabetes** yang mencakup 768 baris data pasien. Data ini memiliki tantangan berupa nilai nol pada fitur medis yang seharusnya tidak nol.


**Tabel 4.1: Profil Data Hilang (Missing Values) pada Dataset**

| Fitur | Jumlah Nilai Nol | Persentase |
|-------|------------------|------------|
| Insulin | 374 | 48.70% |
| SkinThickness | 227 | 29.56% |
| BloodPressure | 35 | 4.56% |
| BMI | 11 | 1.43% |
| Glucose | 5 | 0.65% |

**Penjelasan Tabel 4.1:**
Tabel ini menunjukkan bahwa hampir separuh (48.7%) data **Insulin** hilang (bernilai nol). Hal ini menjadi masalah besar karena data yang tidak lengkap dapat membuat hasil prediksi menjadi tidak akurat. Oleh karena itu, kita perlu teknik "imputasi" (pengisian data kosong) yang cerdas.

## 4.2 Hasil Analisis Data Eksploratif (EDA)

### 4.2.1 Analisis Pentingnya Fitur
![Feature Importance](C:\Users\syaif\.gemini\antigravity\brain\4ad10275-3e66-47c0-8499-87d5ee4f92f4\plots\deep_eda\feature_importance.png)
**Gambar 4.1: Peringkat Pengaruh Fitur terhadap Diagnosa Diabetes**

**Penjelasan Gambar 4.1:**
Grafik ini memberi tahu kita fitur mana yang paling "berbobot". Terlihat bahwa **Glucose** (kadar gula) adalah faktor paling menentukan diikuti oleh **BMI** (berat badan). Artinya, kadar gula darah adalah informasi paling penting bagi komputer untuk menebak seseorang sakit diabetes atau tidak.

### 4.2.2 Analisis Outlier
![Outliers Boxplot](C:\Users\syaif\.gemini\antigravity\brain\4ad10275-3e66-47c0-8499-87d5ee4f92f4\plots\deep_eda\outliers_boxplot.png)
**Gambar 4.2: Distribusi dan Data Ekstrim (Outlier) pada Setiap Fitur**

**Penjelasan Gambar 4.2:**
Kotak-kotak ini menunjukkan sebaran data. Titik-titik yang berada jauh di luar kotak disebut "outlier" (data ekstrim). Contohnya pada **Insulin**, banyak pasien yang memiliki nilai sangat tinggi jauh di atas rata-rata orang lain. Data ekstrim ini perlu diperhatikan agar tidak membingungkan model prediksi.

## 4.3 Hasil Eksperimen Imputasi Data


**Tabel 4.2: Perbandingan Performa Model Berdasarkan Teknik Imputasi**

| Algoritma | Akurasi | F1-Score | ROC-AUC |
|-----------|---------|----------|---------|
| Median (Sederhana) | 0.7489 | 0.6027 | 0.8174 |
| Optimized KNN | 0.7403 | 0.6104 | 0.8256 |
| MICE (Linear) | 0.7532 | 0.6069 | 0.8284 |
| MissForest (RF) | 0.7229 | 0.5676 | 0.8316 |

**Penjelasan Tabel 4.2:**
Tabel ini membandingkan empat cara mengisi data kosong.
- **MICE** memberikan **Akurasi** tertinggi (75.32%), artinya tebakannya paling sering benar secara keseluruhan.
- **MissForest** memberikan nilai **ROC-AUC** tertinggi (0.8316), artinya teknik ini paling jago dalam membedakan antara orang sehat dan sakit meskipun data yang diisi sangat kompleks.

![Heatmap Performa](C:\Users\syaif\.gemini\antigravity\brain\4ad10275-3e66-47c0-8499-87d5ee4f92f4\plots\report_figures\fig3_performance_heatmap.png)
**Gambar 4.3: Heatmap Visualisasi Matriks Performa Komparatif**

## 4.4 Pembahasan

### 4.4.1 Analisis Dampak Distribusi
![Distribusi Insulin](C:\Users\syaif\.gemini\antigravity\brain\4ad10275-3e66-47c0-8499-87d5ee4f92f4\plots\report_figures\fig1_insulin_distribution.png)
**Gambar 4.4: Perbandingan Bentuk Distribusi Data Insulin Sebelum dan Sesudah Imputasi**

**Penjelasan Gambar 4.4:**
Gambar ini menunjukkan bagaimana cara kita mengisi data kosong mengubah "wajah" data. Garis biru (Median) terlihat sangat tajam dan tidak alami. Sementara garis merah (MissForest) lebih landai dan alami, yang berarti MissForest berhasil mengisi data kosong dengan nilai yang lebih masuk akal secara medis.

### 4.4.2 Stabilitas Klasifikasi
![Kurva Performa](C:\Users\syaif\.gemini\antigravity\brain\4ad10275-3e66-47c0-8499-87d5ee4f92f4\plots\report_figures\fig2_performance_curves.png)
**Gambar 4.5: Kurva ROC dan Precision-Recall untuk Menilai Stabilitas Prediksi**

**Penjelasan Gambar 4.5:**
Semakin melengkung garis ke pojok kiri atas, semakin bagus. Garis merah (**MissForest**) berada sedikit lebih tinggi dari yang lain pada kurva ROC. Ini membuktikan bahwa menggunakan kecerdasan buatan (Random Forest) untuk menebak data yang hilang memberikan hasil akhir yang lebih stabil.

### 4.4.3 Implikasi pada Teknologi Informasi Kesehatan
Hasil ini sangat penting bagi pengembang aplikasi kesehatan. Jika kita hanya mengisi data kosong dengan nilai rata-rata (Median), sistem mungkin akan memberikan diagnosa yang kurang tepat. Dengan teknik **MissForest** atau **MICE**, sistem menjadi lebih "cerdas" dan aman digunakan oleh tenaga medis.

## 4.5 Keterbatasan Penelitian
Meskipun canggih, teknik **MissForest** membutuhkan waktu hitung yang lebih lama. Untuk komputer dengan spesifikasi rendah atau aplikasi yang sangat cepat, teknik **MICE** adalah jalan tengah terbaik karena cepat dan tetap akurat.
