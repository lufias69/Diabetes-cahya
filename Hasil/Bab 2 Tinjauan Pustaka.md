# Bab 2: Tinjauan Pustaka

Bab ini menyajikan telaah terhadap penelitian-penelitian terdahulu yang relevan dengan topik prediksi diabetes dan teknik imputasi data medis. Fokus tinjauan adalah pada publikasi internasional bereputasi tinggi dalam lima tahun terakhir (2020-2025).

## 2.1 Prediksi Diabetes Menggunakan Machine Learning
Prediksi dini diabetes merupakan area penelitian komputasi kesehatan yang sangat aktif. Penelitian terbaru oleh **Rahman dkk. (2025)** dalam jurnal *Diagnostics* (SJR Q1) menegaskan bahwa performa model prediksi sangat bergantung pada kualitas fase pra-pemrosesan data. Mereka menemukan bahwa penggunaan algoritma *boosting* seperti XGBoost dan LGBM memberikan akurasi yang lebih tinggi bila dikombinasikan dengan penanganan data hilang yang sistematis. Selain itu, **Rahman dkk. (2025b)** dalam *ETASR* (SJR Q2) memperkenalkan alur pemrosesan data sekuensial yang menggunakan MICE untuk menangani data hilang sebelum klasifikasi.

Senada dengan hal tersebut, **Rahman, Islam, dan Rahman (2023)** dalam *Scientific Reports* menunjukkan bahwa optimasi data, termasuk penanganan kelas yang tidak seimbang (*imbalanced class*) dan imputasi yang tepat, dapat meningkatkan reliabilitas model prediksi diabetes pada dataset yang memiliki banyak data hilang implisit. Pendekatan lain juga dieksplorasi oleh peneliti dalam studi **IIETA (2024)** yang mengkombinasikan metode resampling SMOTE-ENN untuk mengatasi ketidakseimbangan kelas pada dataset diabetes.

## 2.2 Teknik Imputasi Data Medis
Penanganan data hilang dalam rekam medis elektronik (EHR) merupakan tantangan teknis utama. **Barrabés dkk. (2025)** dalam survei komprehensif mereka melalui *IEEE Xplore* mencatat kemajuan signifikan dalam teknik imputasi biomedis, menyoroti bahwa pemilihan algoritma yang tepat sangat krusial bagi integritas data medis.

### 2.2.1 Keunggulan Metode Iteratif (MissForest dan MICE)
**Speiser dkk. (2020)** melakukan studi komprehensif dalam *Journal of Biomedical Informatics* (SJR Q1) yang membandingkan berbagai metode imputasi untuk model Random Forest. Hasil penelitian mereka menunjukkan bahwa metode iteratif seperti **MICE** dan **MissForest** secara konsisten mengungguli metode imputasi sederhana (seperti Mean atau Median) karena kemampuannya dalam menangkap hubungan multivariat. Hal ini didukung oleh **Joel dkk. (2025)** yang memposisikan MissForest sebagai metode unggulan dalam dataset diagnostik kesehatan.

### 2.2.2 Konteks dan Karakteristik Data
Meskipun metode iteratif sering dinyatakan sebagai yang terbaik, **Arshadi dan Saleem (2022)** menekankan bahwa efektivitas teknik imputasi bersifat dependen terhadap konteks data. Dalam konteks dataset Pima Indians, **Al-Milli dan Abu-Dalhoum (2021)** mengeksplorasi penggunaan KNN sederhana sebagai solusi awal namun mencatat keterbatasannya pada distribusi data yang kompleks. Studi **SVM Regression (2023)** menawarkan alternatif dengan menggunakan regresi SVM untuk mengisi nilai yang hilang, membuktikan bahwa pendekatan berbasis model dapat meminimalkan kesalahan klasifikasi.

## 2.3 Matriks Perbandingan Penelitian Terdahulu
Berikut adalah ringkasan dari 12 penelitian terdahulu yang menjadi acuan dalam studi ini:

**Tabel 2.1: Matriks Perbandingan Penelitian Terdahulu (2020-2025)**

| No | Peneliti (Tahun) | Tema Penelitian | Data yang Digunakan | Metode | Hasil Utama |
|----|------------------|-----------------|---------------------|--------|-------------|
| 1 | **Rahman dkk. (2025)** | Prediksi dengan Boosting | Pima Indians Diabetes | XGBoost, LGBM | Boosting meningkatkan akurasi secara signifikan. |
| 2 | **Rahman dkk. (2025b)**| Pipeline Preprocessing | Pima Indians Diabetes | MICE, RF, SVM | Preprocessing sekuensial krusial bagi reliabilitas. |
| 3 | **Joel dkk. (2025)** | Komparasi Imputasi Medis | Dataset Diagnostik | MissForest, MICE | MissForest berperforma terbaik (RMSE rendah). |
| 4 | **Barrabés dkk. (2025)**| Survei Imputasi Biomedis | Biomedical Records | Systematic Review | Kemajuan teknik AI dalam mengatasi data hilang. |
| 5 | **IIETA Study (2024)** | Optimasi Imbalanced Data | Diabetes Records | SMOTE-ENN, RF | Resampling menyeimbangkan performa model. |
| 6 | **RFE-MF Study (2024)** | Advanced MissForest | Medical Applications | RFE-MissForest | Seleksi fitur berbasis RF meningkatkan imputasi. |
| 7 | **Rahman dkk. (2023)** | Robust Diabetes Prediction | Pima Indians Diabetes | Imputasi, SMOTE | Akurasi meningkat dengan penanganan imbalance. |
| 8 | **SVM Study (2023)** | SVM Regression Imputation | Pima Indians Diabetes | SVM Regression | Regresi SVM efektif mengisi nilai hilang medis. |
| 9 | **Arshadi (2022)** | Context-dependent Study | Medical Data | KNN, MICE, Median | Imputasi terbaik bergantung pada struktur data. |
| 10 | **Jantan dkk. (2021)** | Clinical Data Imputation | Clinical Datasets | Systematic Review | MICE/KNN standar utama data klinis. |
| 11 | **Al-Milli (2021)** | Prediction with Imputation| Pima Indians Diabetes | Median, KNN | Penanganan nilai nol mencegah bias diagnosa. |
| 12 | **Speiser (2020)** | Imputation in RF | Biomedical Data | MissForest, MICE | Metode iteratif unggul di Random Forest. |

## 2.4 Posisi Penelitian
Dibandingkan dengan 12 penelitian di atas, penelitian ini memposisikan diri untuk mengevaluasi secara mendalam stabilitas **MissForest** dan **MICE** khusus pada arsitektur **Random Forest** dengan penekanan pada visualisasi pergeseran densitas data. Hal ini memberikan nilai tambah berupa pemahaman tidak hanya pada skor akurasi (seperti mayoritas studi di atas), tetapi juga pada integritas statistik data pasca-imputasi.
