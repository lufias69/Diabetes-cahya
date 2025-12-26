# Bab 3: Metodologi Penelitian

Bab ini menjelaskan landasan teori, algoritma, dan prosedur teknis yang digunakan dalam penelitian ini. Fokus utama bab ini adalah pada metodologi pengolahan data hilang dan arsitektur model klasifikasi secara sistematis.

## 3.1 Alur Penelitian
Berikut adalah diagram alur yang menggambarkan tahapan penelitian secara menyeluruh:

```mermaid
graph TD
    A[Mulai Penelitian] --> B[Akuisisi Dataset Pima Indians Diabetes]
    B --> C{Identifikasi Data Hilang}
    C -->|Deteksi Nilai 0| D[Pra-pemrosesan: Konversi 0 ke NaN]
    D --> E[Data Splitting: 70% Latih / 30% Uji]
    E --> F[Eksperimen Imputasi]
    F --> G[1. Median Imputation]
    F --> H[2. KNN Imputation]
    F --> I[3. MICE Imputation]
    F --> J[4. MissForest Imputation]
    G & H & I & J --> K[Klasifikasi: Random Forest]
    K --> L[Evaluasi Metrik: Acc, F1, AUC]
    L --> M[Analisis & Pembahasan Hasil]
    M --> N[Selesai]
```

## 3.2 Perbedaan dengan Penelitian Sebelumnya
Meskipun terdapat banyak penelitian mengenai dataset Pima Indians, penelitian ini memiliki perbedaan signifikan guna memberikan kontribusi baru:

1.  **Fokus Komparasi Iteratif**: Berbeda dengan **Al-Milli (2021)** yang fokus pada KNN sederhana, penelitian ini mengeksplorasi **MissForest** dan **Optimized KNN (k=9)** untuk menangkap pola non-linear.
2.  **Analisis Pergeseran Distribusi**: Penelitian ini tidak hanya melihat akurasi akhir, tetapi juga melakukan evaluasi visual terhadap pergeseran densitas data (KDE Plot) akibat proses imputasi—aspek yang jarang dibahas dalam penelitian seperti **Rahman dkk. (2023)**.
3.  **Evaluasi Stabilitas ROC-AUC**: Fokus utama penilaian adalah pada stabilitas model dalam memisahkan kelas (AUC) dibandingkan hanya akurasi mentah, guna memastikan keandalan diagnosa medis.

## 3.3 Deskripsi Dataset
Penelitian ini menggunakan dataset **Pima Indians Diabetes** yang diperoleh dari repositori terbuka (UCI Machine Learning Repository). Dataset ini merupakan standar dalam pengujian algoritma klasifikasi untuk prediksi risiko penyakit kronis (Al-Milli & Abu-Dalhoum, 2021).

### 3.3.1 Karakteristik Data
Dataset terdiri dari 768 observasi dengan 8 fitur numerik. Penggunaan dataset yang memiliki *missing values* implisit berupa nilai nol memerlukan teknik imputasi yang tepat untuk meningkatkan kualitas data latih (Rahman et al., 2023). Berikut adalah rincian fitur yang digunakan:

1.  **Pregnancies**: Frekuensi kehamilan.
2.  **Glucose**: Konsentrasi glukosa plasma.
3.  **BloodPressure**: Tekanan darah diastolik (mm Hg).
4.  **SkinThickness**: Ketebalan lipatan kulit trisep (mm).
5.  **Insulin**: Insulin serum 2 jam (mu U/ml).
6.  **BMI**: Indeks massa tubuh.
7.  **DiabetesPedigreeFunction**: Fungsi probabilitas riwayat keluarga.
8.  **Age**: Usia (tahun).
9.  **Outcome**: Variabel target (0: Normal, 1: Diabetes).

## 3.4 Prosedur Penanganan Data Hilang
Pengolahan data hilang dilakukan dengan mendeteksi fitur $X_j$ di mana $x_{ij} = 0$, yang kemudian dikonversi menjadi $NaN$ mengikuti standar pra-pemrosesan data klinis (Jantan et al., 2021).

### 3.4.1 Imputasi Median
Imputasi median mengganti nilai $x_{ij}$ yang hilang dengan nilai tengah dari kolom $X_j$ (Jantan et al., 2021). Persamaan median adalah:

$$
\text{Median}(X_j) = \begin{cases} 
X_j[\frac{n+1}{2}] & \text{jika } n \text{ ganjil} \\
\frac{X_j[\frac{n}{2}] + X_j[\frac{n}{2} + 1]}{2} & \text{jika } n \text{ genap}
\end{cases}
$$

**Penjelasan Persamaan:**
$X_j$ adalah fitur ke-$j$, dan $n$ adalah jumlah observasi. Teknik ini bersifat robust terhadap pencilan namun dapat mengurangi varians data jika jumlah data hilang terlalu besar.

### 3.4.2 K-Nearest Neighbors (KNN) Imputation
KNN Imputer menggunakan rata-rata dari $k$ tetangga terdekat dengan meminimalkan Jarak Euclidean (Arshadi & Saleem, 2022):

$$
d(i, k) = \sqrt{\sum_{j=1}^{m} (x_{ij} - x_{kj})^2}
$$

**Penjelasan Persamaan Jarak:**
$d(i, k)$ merepresentasikan jarak kemiripan antara dua sampel data. Nilai imputasi $\hat{x}_{ij}$ dihitung sebagai rata-rata dari $k$ tetangga paling mirip:
$$
\hat{x}_{ij} = \frac{1}{k} \sum_{l=1}^{k} x_{lj}
$$

### 3.4.3 Multivariate Imputation by Chained Equations (MICE)
MICE menggunakan model regresi iteratif berbasis model kondisional $P(Y_j | Y_{-j}, \theta)$ untuk mengestimasi nilai hilang berdasarkan korelasi antar variabel (Speiser et al., 2020).

**Penjelasan Persamaan:**
MICE bekerja dengan memprediksi setiap variabel secara berurutan (*chained*) melalui pemodelan setiap fitur sebagai fungsi dari fitur lainnya hingga mencapai titik konvergensi.

### 3.4.4 MissForest (Iterative Imputer with Random Forest)
MissForest adalah teknik imputasi non-parametrik berbasis Random Forest yang tidak memerlukan spesifikasi model eksplisit (Speiser et al., 2020). Persamaan prediksinya adalah:
$$
\hat{Y} = \frac{1}{B} \sum_{b=1}^{B} T_b(x)
$$

**Penjelasan Persamaan:**
$B$ adalah jumlah pohon keputusan, dan $T_b(x)$ adalah prediksi dari masing-masing pohon. Teknik ini sangat efektif untuk menangani interaksi non-linear yang kompleks dalam data medis.

## 3.5 Landasan Teori Klasifikasi: Random Forest
Random Forest menggabungkan banyak pohon keputusan melalui mekanisme *majority voting* untuk meningkatkan stabilitas prediksi (Rigatti, 2021):
$$
H(x) = \text{argmax}_y \sum_{k=1}^{K} I(h_k(x) = y)
$$

## 3.6 Metrik Evaluasi Performa
Evaluasi dilakukan menggunakan metrik Accuracy, F1-Score, dan AUC (Speiser et al., 2020).

### 3.6.1 Accuracy
$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

### 3.6.2 F1-Score
$$
\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

### 3.6.3 Area Under the ROC Curve (AUC)
$$
\text{AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(x)) dx
$$
AUC menunjukkan kemampuan model dalam memisahkan dua kelas pasien (Al-Milli & Abu-Dalhoum, 2021).
