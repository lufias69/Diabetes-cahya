# Laporan Analisis Data Eksploratif (EDA) - Dataset Diabetes

Laporan ini merangkum temuan dari analisis data dasar dan mendalam yang dilakukan pada dataset diabetes.

## 1. Ringkasan Data Dasar
- **Total Baris**: 768
- **Total Fitur**: 8 (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)
- **Target**: Outcome (0: Non-Diabetic, 1: Diabetic)

### Masalah Kualitas Data
Ditemukan nilai nol pada kolom berikut yang kemungkinan mewakili data yang hilang:
- **Glucose**: 5 nol (0.65%)
- **BloodPressure**: 35 nol (4.56%)
- **SkinThickness**: 227 nol (29.56%)
- **Insulin**: 374 nol (48.70%)
- **BMI**: 11 nol (1.43%)

## 2. Temuan Utama (Deep EDA)

### Analisis Signifikansi Statistik
Berdasarkan uji **Mann-Whitney U**, fitur-fitur berikut menunjukkan perbedaan signifikan secara statistik (p < 0.05) antara kelompok pengidap diabetes dan non-diabetes:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- BMI
- DiabetesPedigreeFunction
- Age

*Catatan: Fitur **Insulin** tidak menunjukkan signifikansi statistik yang kuat dalam pengujian awal ini (p = 0.0657).*

### Pentingnya Fitur (Feature Importance)
Menggunakan model **Random Forest**, fitur yang paling berpengaruh terhadap prediksi adalah:
1. **Glucose** (26.7%)
2. **BMI** (16.9%)
3. **Age** (13.2%)
4. **DiabetesPedigreeFunction** (12.3%)

### Analisis Outlier
Ditemukan banyak outlier pada fitur:
- **Insulin** (34 kasus)
- **BloodPressure** (45 kasus)
- **DiabetesPedigreeFunction** (29 kasus)

## 3. Visualisasi Tersedia
Visualisasi hasil analisis dapat ditemukan di direktori `plots/`:
- `correlation_heatmap.png`: Menunjukkan hubungan antar fitur.
- `feature_importance.png`: Peringkat pengaruh fitur.
- `pca_visualization.png`: Visualisasi pengelompokan data dalam 2D.
- `outliers_boxplot.png`: Sebaran outlier untuk setiap fitur.

## 4. Kesimpulan
- **Glucose** adalah prediktor tunggal terkuat.
- Pembersihan data lebih lanjut (imputasi nilai nol) direkomendasikan untuk **Insulin** dan **SkinThickness** sebelum pemodelan prediktif.
- Dataset ini memiliki ketidakseimbangan kelas (lebih banyak non-diabetes), yang perlu diperhatikan saat melatih model machine learning.
