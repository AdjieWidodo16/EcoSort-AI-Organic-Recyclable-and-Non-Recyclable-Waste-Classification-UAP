# EcoSort AI: Organic, Recyclable, and Non-Recyclable Waste Classification Using MobileNetV2 and ResNet50

**Demo langsung:** https://a8djfu7scnxyokldaxx84d.streamlit.app/

## Deskripsi Proyek

### Latar Belakang
Pemilahan sampah sering keliru karena orang tidak yakin suatu benda termasuk organik, daur ulang, atau residu. Sampah yang tercampur lebih sulit diolah.

### Tujuan
- Membangun aplikasi web yang mengklasifikasikan foto sampah ke dalam 3 kelas.
- Membandingkan dua model deep learning, MobileNetV2 dan ResNet50.

## Dataset

| Kelas | Arti | Sumber | Folder yang dipakai |
|---|---|---|---|
| O | Organik | [Waste Classification Data v2](https://www.kaggle.com/datasets/sapal6/waste-classification-data-v2) | O |
| R | Daur ulang | [Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | paper, cardboard, plastic, metal, green-glass, brown-glass, white-glass |
| N | Residu / penanganan khusus | [Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | trash, battery, shoes |

Setiap kelas berisi 2.400 gambar (total 7.200). Duplikat persis dibuang. Data dibagi 70/15/15 (seed 42): 5.040 latih, 1.080 validasi, 1.080 test.

## Deskripsi Model

Kedua model memakai transfer learning dengan bobot ImageNet.

1. **Tahap awal:** base model dibekukan, learning rate 1e-3, maksimal 10 epoch.
2. **Fine-tuning:** 30 layer terakhir dibuka, learning rate 1e-5, maksimal 15 epoch.

EarlyStopping memantau validation loss. Augmentasi: flip, rotasi, dan zoom.

## Hasil dan Analisis

| Metrik | MobileNetV2 | ResNet50 |
|---|---|---|
| Validation loss terbaik | **0,0995** | 0,1121 |
| Test accuracy | 95,83% | **96,39%** |
| Macro F1 (test) | 0,9583 | **0,9639** |
| Recall N | **97,50%** | 95,83% |
| Recall O | 96,11% | **97,22%** |
| Recall R | 93,89% | **96,11%** |

### Confusion Matrix

**MobileNetV2**

![Confusion matrix MobileNetV2](hasil/mobilenetv2_cm_v2.png)

**ResNet50**

![Confusion matrix ResNet50](hasil/resnet50_cm_v2.png)

### Analisis
- Fine-tuning menurunkan validation loss pada kedua model.
- Pada MobileNetV2, kesalahan terbanyak adalah R ditebak O (13 gambar).
- ResNet50 mulai menunjukkan overfitting: akurasi latih sekitar 99,5%, validasi sekitar 96%.

### Model yang Dipilih: MobileNetV2
Validation loss MobileNetV2 lebih rendah. Akurasi test ResNet50 memang lebih tinggi, tetapi selisihnya hanya 6 dari 1.080 gambar, sedangkan MobileNetV2 jauh lebih ringan (9,6 MB) sehingga cocok untuk deployment.

### Uji Coba Informal
7 gambar (sebagian dari internet) diuji pada aplikasi dan seluruhnya benar. Jumlah ini terlalu sedikit untuk mengukur akurasi di dunia nyata.

## Fitur Aplikasi
- Unggah gambar atau ambil foto dengan kamera.
- Persentase tiap kelas dan saran tempat sampah.
- Peringatan "Kurang yakin" jika keyakinan di bawah 70%.
- Tab performa model
- Sidebar penjelasan kelas

## Instalasi dan Menjalankan Aplikasi

Prasyarat: Python 3.13 dan Git.

```bash
git clone https://github.com/AdjieWidodo16/EcoSort-AI-Organic-Recyclable-and-Non-Recyclable-Waste-Classification-UAP.git
cd EcoSort-AI-Organic-Recyclable-and-Non-Recyclable-Waste-Classification-UAP
py -3.13 -m pip install pdm
py -3.13 -m pdm install
py -3.13 -m pdm run streamlit run app.py
```

Perintah di atas untuk Windows. Di Linux atau macOS, ganti `py -3.13` dengan `python3.13`.

## Struktur Repositori
- `app.py`: aplikasi Streamlit
- `notebooks/`: notebook training
- `hasil/`: confusion matrix, laporan, dan file JSON hasil
- `pyproject.toml`, `pdm.lock`, `requirements.txt`: dependensi

## Keterbatasan
- Kelas O berasal dari sumber berbeda, sehingga model bisa saja mengenali gaya foto, bukan bendanya.
- Ada sedikit gambar O yang tidak sesuai.
- Sepatu masih bisa dipakai ulang, dan baterai butuh penanganan khusus.
