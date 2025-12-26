# Ide Penelitian Teknologi Informasi (IT) Berdasarkan Analisis Diabetes

Berdasarkan hasil EDA, berikut adalah beberapa area penelitian di bidang Teknologi Informasi yang dapat dikembangkan menggunakan dataset ini:

## 1. Pengembangan Sistem Pendukung Keputusan Klinis (CDSS)
- **Topik**: "Rancang Bangun Early Warning System Berbasis Machine Learning untuk Deteksi Dini Diabetes."
- **Relevansi IT**: Fokus pada pengembangan *backend* API dan *dashboard* interaktif yang memberikan probabilitas risiko secara real-time berdasarkan input parameter seperti Glucose dan BMI.

## 2. Studi Komparasi Algoritma Imputasi Data Medis
- **Topik**: "Evaluasi Dampak Teknik Imputasi (Median vs KNN vs MICE) terhadap Akurasi Prediksi pada Dataset Medis Sparse."
- **Relevansi IT**: Mengingat hampir 50% data `Insulin` adalah nol (missing), penelitian ini sangat relevan untuk mengoptimalkan *data preprocessing pipeline* dalam data science.

## 3. Optimasi Klasifikasi pada Dataset Tidak Seimbang (Imbalanced Data)
- **Topik**: "Penerapan Teknik SMOTE dan Algoritma Ensemble (XGBoost/LightGBM) untuk Penanganan Class Imbalance pada Data Diagnosa Medis."
- **Relevansi IT**: Penelitian tentang efisiensi algoritma dalam menangani dataset di mana jumlah pasien sehat jauh lebih banyak daripada pasien sakit.

## 4. Arsitektur Lightweight untuk Perangkat Mobile/IoT
- **Topik**: "Optimasi Model Prediksi Diabetes yang Ringan (Lightweight) untuk Implementasi pada Perangkat Mobile dengan Sumber Daya Terbatas."
- **Relevansi IT**: Fokus pada kompresi model agar bisa berjalan secara *offline* di smartphone atau perangkat IoT tanpa membutuhkan server GPU yang besar.

## 5. Visualisasi Data dan Analisis Cluster
- **Topik**: "Eksplorasi Dimensi Data Medis Menggunakan PCA dan t-SNE untuk Klasterisasi Risiko Pasien Berdasarkan Pola Gaya Hidup."
- **Relevansi IT**: Fokus pada aspek UI/UX dan penyajian data multidimensi agar mudah dipahami oleh tenaga medis praktisi.

---
**Rekomendasi Utama**: Mengingat variabel **Glucose** dan **BMI** memiliki korelasi terkuat, penelitian yang menitikberatkan pada integrasi sensor glukosa dan berat badan (Smart Health Devices) dengan algoritma prediksi akan sangat menarik di bidang IT Healthcare.
