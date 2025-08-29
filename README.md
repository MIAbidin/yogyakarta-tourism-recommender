# Laporan Proyek Machine Learning - Muhammad Irfan Abidin

## Daftar Isi

- [Project Overview](#Project-Overview)
- [Business Understanding](#business-understanding)
- [Data Understanding](#data-understanding)
- [Data Preparation](#data-preparation)
- [Modeling](#modeling)
- [Evaluation](#evaluation)
- [Referensi](#referensi)

## Project Overview

<img src="https://i.imgur.com/SJj9uAp.png" alt="picture 9" style="display: block; margin: auto; width: 50%;">


Yogyakarta, sering disebut sebagai "Kota Pelajar" dan "Kota Budaya," adalah salah satu tujuan wisata utama di Indonesia setelah Bali. Kota ini terkenal dengan kekayaan budaya dan warisan sejarahnya, yang menjadikannya magnet bagi wisatawan domestik dan internasional. Berbagai penelitian telah mengkaji berbagai aspek pariwisata di Yogyakarta, mulai dari strategi pengembangan hingga dampak ekonomi dan sosial.

Salah satu daya tarik utama Yogyakarta adalah kekayaan budayanya. Museum Puro Pakualaman, misalnya, merupakan salah satu objek wisata budaya yang memiliki potensi besar untuk menarik pengunjung. Museum ini menampilkan berbagai atraksi budaya seperti pergantian prajurit (Bregodo), jemparingan (panahan tradisional), tarian klasik dan modern, wayang, serta berbagai peninggalan sejarah yang masih asli.<sup>[[1]](https://jurnal.ampta.ac.id/index.php/MWS/article/view/111)</sup> Selain itu, Keraton Yogyakarta juga menjadi destinasi utama yang menawarkan pengalaman wisata berbasis budaya yang kaya, dengan berbagai aspek warisan budaya Jawa yang dipertahankan.<sup>[[2]](https://doi.org/10.1080/1743873X.2018.1494182)</sup>

Selain wisata budaya, Yogyakarta juga dikenal dengan keindahan alamnya. Pantai Parangtritis, Candi Prambanan, dan Kebun Binatang Gembira Loka adalah beberapa objek wisata alam yang paling banyak dikunjungi di Daerah Istimewa Yogyakarta (DIY).<sup>[[3]](https://jurnal.ampta.ac.id/index.php/MWS/article/view/109)</sup> Di sisi lain, wisata air seperti Lava Bantal dan Embung Tegal Tirto di Desa Jogotirto, Sleman, juga menjadi daya tarik tersendiri bagi wisatawan yang mencari pengalaman rekreasi yang berbeda.<sup>[[4]](https://jurnal.ampta.ac.id/index.php/MWS/article/view/115)</sup>

Namun, wisatawan sering menghadapi tantangan dalam memilih destinasi yang sesuai dengan preferensi mereka di tengah beragamnya pilihan yang tersedia. Dalam konteks ini, sistem rekomendasi berbasis Machine Learning dapat memberikan solusi dengan menyarankan destinasi yang relevan berdasarkan data historis dan preferensi pengguna.

Sistem rekomendasi ini akan membantu meningkatkan pengalaman wisatawan dengan memberikan rekomendasi yang dipersonalisasi. Selain itu, ini juga dapat mendorong sektor pariwisata lokal dengan memberikan eksposur kepada destinasi yang mungkin kurang dikenal.

## Business Understanding

### Problem Statements

- Bagaimana cara membantu wisatawan memilih tempat wisata yang sesuai dengan preferensi mereka berdasarkan kategori dan rating?
- Bagaimana sistem dapat merekomendasikan tempat wisata baru berdasarkan pengalaman pengguna lain?

### Goals

- Membuat sistem rekomendasi berbasis konten untuk menyarankan tempat wisata yang mirip berdasarkan kategori.
- Mengembangkan sistem rekomendasi berbasis kolaborasi yang menggunakan interaksi pengguna untuk memberikan rekomendasi personal.

### Solution Approach

Untuk mencapai tujuan proyek, dua pendekatan solusi yang diusulkan adalah sebagai berikut:

#### 1. Content-Based Filtering  

Pendekatan ini menggunakan fitur dari tempat wisata untuk merekomendasikan destinasi yang mirip dengan preferensi pengguna. Menggunakan algoritma TF-IDF (Term Frequency-Inverse Document Frequency) untuk merepresentasikan fitur kategori tempat wisata dalam bentuk vektor numerik. Mengukur kesamaan antara tempat wisata menggunakan Cosine Similarity untuk mendapatkan skor kemiripan. Dapat menghasilkan rekomendasi tanpa membutuhkan data interaksi pengguna (cold start untuk pengguna baru).

#### 2. Collaborative Filtering  

Pendekatan ini menggunakan interaksi antara pengguna dan tempat wisata (seperti rating) untuk merekomendasikan destinasi yang sesuai. Membangun model rekomendasi berbasis Neural Collaborative Filtering (NCF).Menggunakan Embedding Layer untuk memetakan pengguna dan tempat wisata ke dalam ruang dimensi laten. Optimasi dilakukan dengan Adam Optimizer, sementara evaluasi menggunakan metrik RMSE (Root Mean Squared Error). Mampu menangkap pola interaksi pengguna untuk memberikan rekomendasi yang lebih personal.
Dapat merekomendasikan tempat wisata baru yang sebelumnya tidak mirip secara kategori tetapi relevan secara interaksi pengguna lain.

## Data Understanding

### Informasi Dataset

| Jenis          | Keterangan                                                                 |
|----------------|----------------------------------------------------------------------------|
| **Title**      | Indonesia Tourism Destination                                                    |
| **Source**     | [Kaggle](https://www.kaggle.com/datasets/aprabowo/indonesia-tourism-destination/data) |
| **License**    | Data files © Original Authors                                                         |
| **Usability**  | 8.24                                                                     |

#### **1. Dataset: `tourism_with_id.csv`**

Dataset ini berisi informasi mengenai tempat wisata di 5 kota besar di Indonesia dengan jumlah 437 baris dan 13 kolom. Terdapat missing value pada kolom `Time_Minutes` dan `Unnamed: 11`. Tidak ada data duplikat.

| Nama Fitur       | Tipe       | Deskripsi                                                     |
|-------------------|------------|-------------------------------------------------------------|
| `Place_Id`       | Numerik    | ID unik untuk setiap tempat wisata                           |
| `Place_Name`     | Kategorikal| Nama tempat wisata                                           |
| `Description`    | Teks       | Deskripsi singkat tentang tempat wisata                      |
| `Category`       | Kategorikal| Kategori tempat wisata (misalnya, pantai, museum, dll.)      |
| `City`           | Kategorikal| Kota tempat wisata berada                                    |
| `Price`          | Numerik    | Biaya masuk ke tempat wisata (dalam IDR)                     |
| `Rating`         | Numerik    | Rata-rata rating tempat wisata                               |
| `Time_Minutes`   | Numerik    | Durasi kunjungan yang direkomendasikan (dalam menit)         |
| `Coordinate`     | Teks       | Koordinat geografis tempat wisata (format string lat, long)  |
| `Lat`            | Numerik    | Garis lintang tempat wisata                                  |
| `Long`           | Numerik    | Garis bujur tempat wisata                                    |
| `Unnamed: 11`    | Numerik    | Kolom tidak digunakan                                        |
| `Unnamed: 12`    | Numerik    | Kolom tidak digunakan                                        |

---

#### **2. Dataset: `user.csv`**

Dataset ini berisi data dummy pengguna yang digunakan untuk membuat fitur rekomendasi berdasarkan profil pengguna. Dataset ini memiliki 10.000 baris dan 3 kolom. Tidak ada missing value maupun duplikat.

| Nama Fitur   | Tipe       | Deskripsi                              |
|--------------|------------|----------------------------------------|
| `User_Id`    | Numerik    | ID unik untuk setiap pengguna          |
| `Location`   | Kategorikal| Lokasi/kota asal pengguna              |
| `Age`        | Numerik    | Usia pengguna                          |

---

#### **3. Dataset: `tourism_rating.csv`**

Dataset ini berisi 3 kolom: pengguna, tempat wisata, dan rating yang diberikan, dengan total 300 baris. Tidak ada missing value, tetapi terdapat data duplikat.

| Nama Fitur       | Tipe       | Deskripsi                                           |
|-------------------|------------|---------------------------------------------------|
| `User_Id`        | Numerik    | ID unik untuk setiap pengguna                      |
| `Place_Id`       | Numerik    | ID unik tempat wisata yang dinilai                 |
| `Place_Ratings`  | Numerik    | Rating yang diberikan pengguna (misalnya, skala 1-5)|

---

### Exploratory Data Analysis (EDA)

#### 1. Distribusi Kategori Tempat di Yogyakarta

![picture 0](https://i.imgur.com/g7NMGiP.png)  

- Kategori yang paling banyak adalah Taman Hiburan, menunjukkan bahwa jenis tempat ini cukup populer atau tersedia dalam jumlah yang signifikan.
- Kategori Bahari dan Budaya juga cukup dominan, mencerminkan kekayaan sumber daya alam dan budaya di Yogyakarta.
- Cagar Alam berada di tingkat menengah, sementara Pusat Perbelanjaan memiliki jumlah yang paling sedikit, menunjukkan fokus wisata Yogyakarta lebih pada alam dan budaya dibanding belanja.

#### 2. Distribusi Usia Pengguna di Yogyakarta

![picture 1](https://i.imgur.com/6DQ30Tn.png)  

- Sebagian besar pengguna berada pada rentang usia 20 hingga 35 tahun, menunjukkan bahwa wisata di Yogyakarta menarik bagi kaum muda atau usia produktif.
- Usia pengguna di luar rentang tersebut lebih jarang ditemukan, namun masih ada distribusi kecil di usia yang lebih tua.

#### 3. Rata-rata Rating Berdasarkan Kategori

![picture 2](https://i.imgur.com/qDdtKTE.png)  

- Semua kategori tempat wisata memiliki rating rata-rata yang sangat tinggi, mendekati atau lebih dari 4.0, yang mengindikasikan kepuasan wisatawan secara umum terhadap berbagai jenis destinasi di Yogyakarta.
- Budaya, Cagar Alam, dan Taman Hiburan menonjol dengan rata-rata rating tertinggi, menunjukkan daya tarik dan kepuasan yang besar terhadap kekayaan alam dan budaya kota ini.
- Pusat Perbelanjaan memiliki rata-rata rating yang sedikit lebih rendah dibanding kategori lain, mungkin karena pengalaman belanja lebih bervariasi tergantung selera wisatawan.

## Data Preparation

Pada bagian ini, dilakukan serangkaian proses untuk mempersiapkan data sebelum digunakan dalam pemodelan. Langkah-langkah data preparation dilakukan secara berurutan dan dijelaskan alasannya sebagai berikut:

### 1. Filltering Data

- Dataset `tourism_with_id` difilter menggunakan kondisi `place['City'] == 'Yogyakarta'` untuk hanya menyertakan tempat wisata di Yogyakarta.
- Memastikan analisis dan rekomendasi hanya dilakukan untuk tempat wisata di Yogyakarta, sesuai dengan kebutuhan sistem.

### 2. Menghapus Kolom yang Tidak Relevan

- Menghapus kolom yang tidak relevan seperti `Time_minutes`, `Unnamed: 11`, dan `Unnamed: 12` menggunakan `drop(columns=['Time_minutes', 'Unnamed: 11', 'Unnamed: 12'], axis=1)`.  

- Kolom yang tidak relevan dan terdapat missing values tidak memberikan informasi yang berguna untuk pemodelan dan hanya akan menambah kompleksitas dataset. Oleh karena itu, kolom-kolom tersebut dihapus untuk menjaga agar dataset tetap sederhana dan fokus pada informasi yang dibutuhkan untuk model.

### 3. Menggabungkan Data

- Dataset `tourism_rating` digabung dengan dataset `tourism_with_id` menggunakan kolom Place_Id untuk mendapatkan data rating tempat wisata di Yogyakarta. Dataset `user` digabung dengan `tourism_rating` untuk mendapatkan informasi pengguna yang relevan.
- Penggabungan ini memastikan semua informasi yang diperlukan (tempat, pengguna, dan rating) berada dalam satu kerangka kerja sehingga mempermudah analisis dan pemodelan.

### 4. Menyortir dan Menyusun Data

- Menyortir dataset berdasarkan `Place_Id` menggunakan `sort_values('Place_Id', ascending=True)`.  

- Penyusunan data memungkinkan urutan yang konsisten dalam dataset, yang penting untuk memastikan bahwa setiap tempat wisata teridentifikasi secara unik dan dapat diproses dengan benar dalam pemodelan. Penyusunan ini juga memudahkan analisis lebih lanjut.

### 5. Memeriksa Keunikan ID Tempat dan Kategori

- Memeriksa keunikan `Place_Id` dengan `len(fix_tourism.Place_Id.unique())` dan kategori tempat wisata dengan `fix_tourism.Category.unique()`.  

- Memeriksa keunikan `Place_Id` memastikan tidak ada duplikasi ID tempat wisata yang dapat menyebabkan bias dalam pemodelan. Selain itu, memeriksa kategori tempat wisata memungkinkan kita memahami distribusi kategori yang ada dalam dataset, yang berguna dalam analisis lebih lanjut dan dalam pemodelan berbasis fitur kategorikal.

### 6. Menghapus Duplikasi Data

- Menghapus duplikasi data berdasarkan kolom `Place_Id` menggunakan `drop_duplicates('Place_Id')`.  

- Duplikasi data dapat menyebabkan bias dalam model dan analisis. Menghapus duplikasi memastikan bahwa setiap tempat wisata hanya muncul sekali, sehingga hasil analisis dan prediksi model menjadi lebih akurat.

### 7. Menyiapkan Data untuk Pemodelan

- Mengonversi kolom `Place_Id`, `Place_Name`, dan `Category` menjadi daftar menggunakan `tolist()` dan membangun DataFrame baru bernama `tourism_new`.  

- Memisahkan kolom-kolom yang relevan ke dalam daftar dan membangun DataFrame baru memudahkan dalam mengelola data dan mempersiapkannya untuk langkah selanjutnya dalam pemodelan. Hal ini juga memungkinkan kita untuk memiliki kontrol lebih baik terhadap struktur data yang digunakan.

### 8. TF-IDF dan Representasi Numerik

- Menggunakan **TfidfVectorizer** untuk membuat representasi numerik kategori wisata. Kolom `tourism_category` diproses dengan mengganti spasi menjadi `_`. TF-IDF digunakan untuk mengubah kategori menjadi matriks sparse yang merepresentasikan tingkat kepentingan setiap kategori.  

- Mengubah data kategorikal menjadi format numerik yang dapat digunakan untuk menghitung kesamaan tempat wisata.

### 9. Encoding Data

- Melakukan encoding untuk kolom `User_Id` dan `Place_Id`dan diubah menjadi nilai integer menggunakan `user_to_user_encoded` dan `place_to_place_encoded`. Mapping ini mempermudah pemrosesan data dalam model berbasis matriks.  

- Memetakan data ke format yang dapat diolah oleh algoritma machine learning.

### 10. Normalisasi Data

- Kolom rating dinormalisasi ke skala 0–1 menggunakan `(x - min_rating) / (max_rating - min_rating)`.  

- Normalisasi mengurangi bias akibat skala nilai yang berbeda, sehingga model dapat belajar lebih efektif.

### 11. Pengacakan data

- Dataset diacak menggunakan `sample(frac=1, random_state=42)` untuk memastikan distribusi data yang merata antara training dan validation set.  

- Menghindari bias akibat urutan data yang berurutan.

### 12. Splitting Data

- Dataset dibagi menjadi **training** dan **validation** set dengan rasio 80:20.  

- Memastikan model dilatih pada data yang terpisah dari data evaluasi untuk mengukur kinerja model secara adil.

## Modeling

Pada tahap ini, dilakukan pengembangan model sistem rekomendasi menggunakan dua pendekatan berbeda: Content-Based Filtering dan Collaborative Filtering. Kedua model digunakan untuk menghasilkan rekomendasi tempat wisata di Yogyakarta berdasarkan preferensi pengguna.

### 1. Content-Based Filtering

Pendekatan ini menggunakan **Cosine Similarity** untuk menghitung tingkat kemiripan antara tempat wisata berdasarkan informasi kategori tempat wisata.  

- Kelebihan:

  - Tidak memerlukan data rating dari pengguna, sehingga cocok untuk tempat wisata baru.
  - Prosesnya cepat karena berbasis informasi fitur (kategori tempat).

- Kekurangan:

  - Tidak dapat memperhitungkan preferensi pengguna secara langsung.
  - Rekomendasi terbatas pada tempat wisata yang memiliki kategori serupa.

- Tahapan Cara Kerja

  1. **Representasi Data**  
    Informasi kategori tempat wisata digunakan sebagai dasar untuk menghitung kemiripan antar tempat wisata.

  2. **Menghitung Kemiripan dengan Cosine Similarity**  
      - **Cosine Similarity** digunakan untuk membandingkan vektor representasi tempat wisata.
      - Kemiripan dihitung berdasarkan sudut antar vektor dalam ruang berdimensi tinggi, dengan nilai keluaran berkisar antara 0 hingga 1. Nilai 1 menunjukkan dua tempat wisata sangat mirip.

  3. **Pemberian Rekomendasi**  
    Tempat wisata dengan nilai kemiripan tertinggi terhadap tempat wisata pilihan pengguna disarankan sebagai rekomendasi.

- Hasil Rekomendasi:  
Untuk tempat wisata Pantai Parangtritis, berikut adalah hasil rekomendasinya berdasarkan kategori Bahari:  

  | **Tourism Name**            | **Tourism Category** |
  |-----------------------------|----------------------|
  | Pantai Congot               | Bahari               |
  | Pantai Sundak               | Bahari               |
  | Pantai Depok Jogja          | Bahari               |
  | Hutan Mangrove Kulon Progo  | Bahari               |
  | Pantai Sadranan             | Bahari               |

  Rekomendasi ini menunjukkan tempat wisata dengan kategori yang sama, yaitu Bahari, yang memiliki kemiripan dengan Pantai Parangtritis. Hal ini memungkinkan pengguna untuk menjelajahi tempat wisata lain yang memiliki tema dan pengalaman serupa, seperti pantai dan alam pesisir.

### 2. Collaborative Filtering

Pada pendekatan ini, digunakan model **RecommenderNet**, yaitu jaringan saraf tiruan khusus untuk sistem rekomendasi. Model ini dirancang untuk mempelajari pola interaksi antara pengguna dan tempat wisata guna memberikan rekomendasi yang personal.


- Kelebihan: 
  - Menggunakan data rating pengguna, sehingga dapat memberikan rekomendasi yang lebih personal.
  - Dapat menemukan pola tersembunyi dalam interaksi pengguna dengan tempat wisata.

- Kekurangan:
  - Membutuhkan data interaksi (rating), sehingga tidak dapat merekomendasikan tempat wisata baru tanpa data pengguna.
  - Proses pelatihan model lebih kompleks dan membutuhkan waktu lebih lama dibandingkan pendekatan berbasis konten.

- Tahapan Cara kerja

  1. **Arsitektur Model RecommenderNet**  
      - **Embedding Layers**:  
        - Representasi pengguna dan tempat wisata diubah menjadi vektor berdimensi rendah.
        - Embedding ini menangkap informasi hubungan antara pengguna dan tempat wisata.  
      - **Dot Product**:  
        - Tingkat kesesuaian antara pengguna dan tempat wisata dihitung menggunakan operasi dot product antara embedding pengguna dan embedding tempat wisata.
      - **Dropout Layers**:  
        - Digunakan untuk mencegah overfitting selama pelatihan.
      - **Sigmoid Activation**:  
        - Fungsi aktivasi sigmoid digunakan untuk memprediksi probabilitas rating antara 0 dan 1.

  2. **Pelatihan Model**  
      - **Optimizer**: Adam digunakan untuk mempercepat konvergensi.
      - **Loss Function**: Binary Crossentropy digunakan untuk meminimalkan perbedaan antara prediksi model dan data aktual.
      - **Early Stopping**: Digunakan untuk menghentikan pelatihan ketika akurasi validasi tidak meningkat.

  3. **Pemberian Rekomendasi**  
    Tempat wisata yang belum pernah dikunjungi pengguna diprediksi ratingnya, dan tempat wisata dengan prediksi tertinggi direkomendasikan.

- Hasil Rekomendasi:  
 a. Tempat Wisata yang Sudah Dikunjungi oleh User 168:

  | **Tourism Name**                        | **Category**         |
  |-----------------------------------------|----------------------|
  | Situs Warungboto                        | Taman_Hiburan        |
  | Alun Alun Selatan Yogyakarta            | Taman_Hiburan        |
  | Blue Lagoon Jogja                       | Taman_Hiburan        |
  | Grojogan Watu Purbo Bangunrejo          | Taman_Hiburan        |
  | Goa Rancang Kencono                     | Cagar_Alam           |
  | Pantai Ngobaran                         | Bahari               |
  | Pasar Kebon Empring Bintaran            | Pusat_Perbelanjaan   |
  | Kampung Wisata Dipowinatan              | Budaya               |
  | Pintoe Langit Dahromo                   | Cagar_Alam           |
  | Pantai Sedahan                          | Bahari               |
  | Pantai Ngandong                         | Bahari               |
  | Galaxy Waterpark Jogja                  | Taman_Hiburan        |

  Ini adalah daftar tempat wisata yang sudah dikunjungi oleh User 168, yang memberikan gambaran tentang preferensi pengguna. Tempat-tempat ini meliputi berbagai kategori, seperti Taman Hiburan, Bahari, Cagar Alam, dan Pusat Perbelanjaan.

  b. Tempat Wisata yang Direkomendasikan untuk User 168:

  | **No** | **Tourism Name**                      | **Category**         |
  |--------|---------------------------------------|----------------------|
  | 1      | Watu Goyang                           | Budaya               |
  | 2      | Alun-alun Utara Keraton Yogyakarta    | Budaya               |
  | 3      | Gumuk Pasir Parangkusumo              | Taman_Hiburan        |
  | 4      | Air Terjun Kedung Pedut               | Cagar_Alam           |
  | 5      | Desa Wisata Gamplong                  | Taman_Hiburan        |
  | 6      | Jogja Exotarium                       | Taman_Hiburan        |
  | 7      | Puncak Gunung Api Purba - Nglanggeran | Cagar_Alam           |
  | 8      | Ledok Sambi                           | Cagar_Alam           |
  | 9      | Seribu Batu Songgo Langit             | Cagar_Alam           |
  | 10     | Bukit Wisata Pulepayung               | Cagar_Alam           |

  Rekomendasi ini adalah tempat wisata yang diberikan berdasarkan pola interaksi pengguna yang serupa. Berdasarkan tempat wisata yang sudah dikunjungi oleh User 168, rekomendasi mencakup berbagai kategori, dengan fokus pada Taman Hiburan dan Cagar Alam, yang telah menjadi favorit pengguna sebelumnya.

  - **Watu Goyang** dan **Alun-alun Utara Keraton Yogyakarta** adalah tempat wisata yang berfokus pada aspek budaya dan sejarah, yang mungkin menarik bagi pengguna yang sebelumnya mengunjungi tempat seperti **Kampung Wisata Dipowinatan**.
  - **Gumuk Pasir Parangkusumo** dan **Jogja Exotarium** menawarkan pengalaman Taman Hiburan yang serupa dengan tempat wisata lain yang sudah dikunjungi seperti **Blue Lagoon Jogja** dan **Galaxy Waterpark Jogja**.
  - **Air Terjun Kedung Pedut** dan **Puncak Gunung Api Purba - Nglanggeran** memberikan pengalaman alam yang lebih menantang, sebanding dengan **Pantai Ngobaran** dan **Pantai Sedahan** yang sudah dikunjungi.


## Evaluation

Pada tahap evaluasi ini, dilakukan pengukuran terhadap performa dua pendekatan sistem rekomendasi yang berbeda, yaitu **Content-Based Filtering** (menggunakan Cosine Similarity) dan **Collaborative Filtering** (menggunakan RMSE). Setiap pendekatan memiliki kelebihan dan kekurangan masing-masing, yang akan dijelaskan dalam bagian ini.

### 1. Content-Based Filtering

Pendekatan ini menggunakan **Cosine Similarity** untuk menghitung kesamaan antar objek wisata berdasarkan atribut atau fitur yang dimiliki. Hasilnya berupa rekomendasi objek wisata yang serupa dengan preferensi pengguna.

#### **Formula Cosine Similarity**

Cosine Similarity dihitung dengan formula berikut:
![picture 4](https://i.imgur.com/8JJCEWI.png)  

**Penjelasan:**

- \( A \) dan \( B \) adalah vektor fitur dari dua objek wisata yang dibandingkan.
- Nilai Cosine Similarity berkisar antara 0 (tidak mirip) hingga 1 (sangat mirip).

#### **Kelebihan:**

- **Relevansi Tinggi**, memberikan rekomendasi yang spesifik dan relevan dengan preferensi pengguna.
- **Tidak Membutuhkan Data Pengguna Lain**, hanya bergantung pada atribut objek wisata.

#### **Kekurangan:**

- **Keterbatasan Fitur**, jika data fitur kurang lengkap atau seragam, hasil rekomendasi menjadi terbatas.
- **Cold Start Problem**, tidak dapat merekomendasikan objek wisata yang tidak memiliki atribut fitur.

#### **Hasil Evaluasi**
| tourism_name                     | The Lost World Castle | Wisata Alam Kalibiru | Taman Sungai Mudal | De Mata Museum Jogja | Puncak Gunung Api Purba - Nglanggeran |
|-----------------------------------|-----------------------|----------------------|--------------------|----------------------|---------------------------------------|
| Pantai Congot                     | 0.0                   | 0.0                  | 0.0                | 0.0                  | 0.0                                   |
| Pantai Parangtritis               | 0.0                   | 0.0                  | 0.0                | 0.0                  | 0.0                                   |
| Monumen Yogya Kembali             | 0.0                   | 0.0                  | 0.0                | 1.0                  | 0.0                                   |
| Pantai Ngandong                   | 0.0                   | 0.0                  | 0.0                | 0.0                  | 0.0                                   |
| Taman Budaya Yogyakarta           | 0.0                   | 0.0                  | 0.0                | 1.0                  | 0.0                                   |

Dari matriks di atas, contoh hasil rekomendasi objek wisata berdasarkan kesamaan adalah:

- Jika pengguna menyukai **Monumen Yogya Kembali**, sistem akan merekomendasikan **De Mata Museum Jogja** atau **Taman Budaya Yogyakarta** karena memiliki nilai kesamaan tertinggi (1.0).
- Untuk objek wisata seperti **Pantai Congot**, **Pantai Parangtritis**, **Pantai Ngandong**, dan **Wisata Alam Kalibiru**, tidak ditemukan objek wisata lain dengan kemiripan yang signifikan (nilai kesamaan 0.0).

### 2. **Collaborative Filtering**

Pendekatan ini memanfaatkan interaksi pengguna dengan objek wisata, seperti rating, untuk memprediksi preferensi pengguna terhadap objek wisata yang belum dinilai. Performa model diukur menggunakan metrik **Root Mean Squared Error (RMSE)**.

#### **Formula RMSE**

RMSE dihitung dengan formula berikut:

![picture 5](https://i.imgur.com/hn8F8XW.png) 

**Penjelasan:**

- ![picture 7](https://i.imgur.com/ZKGKJRB.png) : Rating sebenarnya dari pengguna.
- ![picture 6](https://i.imgur.com/V1b7AIz.png) : Rating yang diprediksi oleh model.

#### **Kelebihan:**

- **Personalisasi Tinggi**, memberikan rekomendasi berdasarkan perilaku pengguna yang serupa.
- **Kemampuan Generalisasi**, dapat merekomendasikan objek wisata baru berdasarkan interaksi pengguna lain.

#### **Kekurangan:**

- **Cold Start Problem**, membutuhkan data interaksi pengguna yang cukup untuk menghasilkan rekomendasi.
- **Skalabilitas**, performa dapat menurun jika jumlah pengguna dan item terlalu besar.

#### **Hasil Evaluasi**

![picture 10](https://i.imgur.com/trBZ1mk.png)  


- **RMSE Data Latih:** 0.3402
- **RMSE Data Uji:** 0.3501  

Hasil ini menunjukkan bahwa model memberikan prediksi yang cukup stabil dan akurat, dengan error yang relatif kecil dan tidak ada indikasi overfitting yang signifikan.

## Kesimpulan

- **Content-Based Filtering** cocok digunakan untuk sistem rekomendasi berbasis atribut yang spesifik, terutama jika tidak ada data interaksi pengguna.
- **Collaborative Filtering** lebih unggul untuk memberikan rekomendasi yang dipersonalisasi berdasarkan perilaku pengguna, meskipun memerlukan data interaksi yang cukup.



## Referensi

[1] Putri, E. D. H. (2017). Pengaruh Wisata Budaya Museum Puro Pakualaman Yogyakarta Terhadap Minat Pengunjung. Media Wisata, 15(2). From [tautan](https://jurnal.ampta.ac.id/index.php/MWS/article/view/111). Retrieved November 28, 2024

[2] Wijayanti, A., & Damanik, J. (2019). Analysis of the tourist experience of management of a heritage tourism product: case study of the Sultan Palace of Yogyakarta, Indonesia. Journal of Heritage Tourism, 14(2), 166–177. From [tautan](https://doi.org/10.1080/1743873X.2018.1494182). Retrieved November 28, 2024

[3] Yulianto, A. (2017). Analisis Objek Daya Tarik Wisata Favorit Berdasarkan Jumlah Pengunjung Di Daerah Istimewa Yogyakarta. Media Wisata, 15(2). From [tautan](https://jurnal.ampta.ac.id/index.php/MWS/article/view/109). Retrieved November 28, 2024

[4] Hadi, W. (2017). Peran Kelompok Sadhar Wisata Dalam Pengembangan Wisata Air Di Desa Jogotirto, Berbah, Sleman, Daerah Istimewa Yogyakarta. Media Wisata, 15(2). From [tautan](https://jurnal.ampta.ac.id/index.php/MWS/article/view/115). Retrieved November 28, 2024

[5] A_Prabowo. (2021). Indonesia Tourism Destination. From [tautan](https://www.kaggle.com/datasets/aprabowo/indonesia-tourism-destination/data). Retrieved November 28, 2024

[6] Machine Learning Terapan - Dicoding Indonesia. (n.d.). From [tautan](https://www.dicoding.com/academies/319-machine-learning-terapan). Retrieved November 01, 2024
