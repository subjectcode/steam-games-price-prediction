# Steam Games Price Prediction

Proyek machine learning untuk menganalisis karakteristik game Steam dan memprediksi harga game (`Price`) berdasarkan informasi yang tersedia pada dataset.

## Tujuan Project

Tujuan proyek ini adalah membangun model regresi yang dapat memperkirakan harga game Steam. Prosesnya mencakup pembersihan data, exploratory data analysis (EDA), feature engineering, pemodelan, evaluasi, interpretasi feature importance, dan simulasi prediksi.

## Dataset

Dataset **Steam Games** diperoleh dari Kaggle.

🔗 [Steam Games Dataset – Kaggle](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset)

Dataset tidak didistribusikan ulang dalam repository ini karena merupakan sumber eksternal.

Dataset memuat informasi game, antara lain `AppID`, nama game, tanggal rilis, estimated owners, Peak CCU, required age, price, discount, DLC count, supported languages, skor Metacritic dan user score, ulasan positif/negatif, achievements, recommendations, playtime, dukungan Windows/Mac/Linux, categories, genres, tags, serta atribut terkait lainnya.

Target yang diprediksi adalah:

```text
Price
```

## Workflow CRISP-DM

Proyek mengikuti alur CRISP-DM sebagai berikut:

1. **Business understanding** — mendefinisikan prediksi harga game sebagai masalah regresi.
2. **Data understanding** — meninjau struktur dataset dan mengeksplorasi distribusi harga, tahun rilis, genre, serta hubungan antarvariabel numerik.
3. **Data preparation** — melakukan data cleaning, feature engineering, dan encoding fitur kategorikal.
4. **Modeling** — melatih Random Forest Regressor, Gradient Boosting Regressor, dan Random Forest dengan transformasi log pada target.
5. **Evaluation** — membandingkan model menggunakan MAE, RMSE, dan R² pada data pengujian.
6. **Prediction** — menggunakan model terbaik untuk mensimulasikan prediksi harga pada data testing.

## Exploratory Data Analysis

EDA menunjukkan bahwa sebagian besar game berada pada rentang harga rendah, sedangkan sebagian kecil memiliki harga yang jauh lebih tinggi. Jumlah game yang tercatat meningkat pada tahun-tahun rilis terbaru. Genre yang umum ditemukan mencakup Action, Indie, Casual, Adventure, dan kombinasi genre lainnya.

Correlation matrix digunakan untuk meninjau hubungan antarvariabel numerik. Variabel seperti `Peak CCU`, `Positive`, `Negative`, dan `Recommendations` menunjukkan hubungan yang relatif lebih kuat dibandingkan banyak variabel lain dalam dataset.

### Visualisasi

#### Distribusi Harga

![Distribusi harga game](images/price_distribution.png)

#### Jumlah Game Berdasarkan Tahun Rilis

![Jumlah game berdasarkan tahun rilis](images/release_year.png)

#### Top Genre

![Top genre](images/top_genres.png)

#### Correlation Matrix

![Correlation matrix](images/correlation_matrix.png)

## Modeling

Model yang diuji:

1. Random Forest Regressor
2. Gradient Boosting Regressor
3. Random Forest Regressor dengan log transformation pada target

Untuk model ketiga, target ditransformasi menggunakan:

```python
y_log = np.log1p(y)
```

Prediksi kemudian dikembalikan ke skala harga asli dengan:

```python
predicted_price = np.expm1(model_rf_log.predict(sample))
```

## Hasil Evaluasi

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 3.1143411850469422 | 10.717911088148085 | 0.29783420357577706 |
| Gradient Boosting | 3.4979050075570903 | 11.047649568482333 | 0.25396508978729593 |
| Random Forest + Log Transform | **2.651041603204103** | **10.01092878281189** | **0.38741252320960906** |

Random Forest dengan log transformation memberikan hasil terbaik pada ketiga metrik evaluasi.

![Perbandingan performa model](images/model_performance.png)

## Feature Importance

Fitur dengan kontribusi tertinggi pada model Random Forest mencakup:

- `Genre_RPG`
- `Linux`
- `Achievements`
- `Positive`
- `Negative`
- `Genre_Action`
- `Category_Steam Leaderboards`
- `Discount`
- `Genre_Strategy`
- `Genre_Adventure`

Hasil ini menunjukkan bahwa genre, dukungan platform, achievements, respons pengguna, kategori, dan diskon berkontribusi terhadap prediksi harga model.

## Contoh Prediksi

Model terbaik digunakan untuk mensimulasikan prediksi harga pada sebagian data testing.

| Actual Price | Predicted Price |
|---:|---:|
| 0.69 | 1.6487 |
| 2.99 | 2.2308 |
| 1.59 | 2.6849 |
| 14.99 | 3.6958 |
| 0.80 | 1.0944 |

## Teknologi

- Python
- NumPy
- pandas
- Matplotlib
- seaborn
- scikit-learn

## Struktur Project

```text
.
├── README.md
├── requirements.txt
├── notebook analisis (.ipynb)
└── images/
    ├── correlation_matrix.png
    ├── model_performance.png
    ├── price_distribution.png
    ├── release_year.png
    └── top_genres.png
```

Simpan gambar pada folder `images/` dengan nama di atas agar referensi visualisasi dalam README tampil di GitHub.

## Menjalankan Project

1. Unduh dataset Steam Games dari Kaggle, lalu sesuaikan lokasi file dataset pada notebook bila diperlukan.
2. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

3. Buka notebook proyek dan jalankan sel dari awal hingga akhir.

## Keterbatasan

- Nilai R² terbaik sebesar 0.38741252320960906 menunjukkan bahwa masih ada variasi harga yang belum dijelaskan oleh fitur yang digunakan.
- Distribusi harga yang tidak merata serta adanya nilai ekstrem dapat memengaruhi hasil model.
- Hasil prediksi digunakan sebagai hasil eksperimen machine learning, bukan sebagai sistem penetapan harga game.

## Kesimpulan

Proyek ini menerapkan alur data science dari pembersihan data hingga simulasi prediksi harga game. Dari tiga model yang diuji, **Random Forest dengan log transformation** merupakan model terbaik, dengan MAE **2.651041603204103**, RMSE **10.01092878281189**, dan R² **0.38741252320960906**.
