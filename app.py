from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

FOLDER = Path(__file__).parent
MODEL_PATH = FOLDER / "model" / "ecosort_mobilenetv2.keras"
BATAS_YAKIN = 0.70

# Urutan mengikuti folder training: N, O, R
KELAS = [
    {
        "nama": "Residu / penanganan khusus",
        "ikon": "⚠️",
        "contoh": "baterai, sepatu, sampah campuran",
        "tempat": "Tempat sampah residu",
        "saran": "Baterai jangan dicampur, bawa ke titik pengumpulan limbah berbahaya. "
                 "Sepatu yang masih layak bisa disumbangkan.",
        "warna": "#5B5F66",
    },
    {
        "nama": "Organik",
        "ikon": "🍌",
        "contoh": "kulit buah, sisa sayur, sisa makanan",
        "tempat": "Tempat sampah organik",
        "saran": "Bisa dijadikan kompos. Pisahkan dari plastik pembungkusnya.",
        "warna": "#2E7D32",
    },
    {
        "nama": "Daur ulang",
        "ikon": "♻️",
        "contoh": "kertas, kardus, plastik, logam, kaca",
        "tempat": "Tempat sampah daur ulang",
        "saran": "Kosongkan, bilas, dan keringkan sebelum dibuang.",
        "warna": "#1565C0",
    },
]


@st.cache_resource
def muat_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prediksi(gambar):
    # Praproses MobileNetV2 sudah ada di dalam model, jadi piksel tetap 0-255
    piksel = tf.image.resize(np.array(gambar), (224, 224))
    return muat_model().predict(tf.expand_dims(piksel, 0), verbose=0)[0]


def kartu_tempat(info):
    st.markdown(
        f"""<div style="background:{info['warna']};color:#fff;
        padding:1.25rem;border-radius:4px 4px 18px 18px;
        border-top:10px solid rgba(0,0,0,.3);margin-bottom:1rem">
        <div style="font-size:1.5rem;font-weight:700">{info['ikon']} {info['tempat']}</div>
        <div>{info['saran']}</div></div>""",
        unsafe_allow_html=True,
    )


def tab_klasifikasi():
    sumber = st.radio("Ambil gambar dari", ["Unggah file", "Kamera"], horizontal=True)
    if sumber == "Unggah file":
        berkas = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png", "webp"])
    else:
        berkas = st.camera_input("Ambil foto sampah")

    if berkas is None:
        st.info("Belum ada foto. Unggah atau ambil foto untuk mulai.")
        return

    try:
        # exif_transpose memperbaiki foto HP yang tampil miring
        gambar = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
    except OSError:
        st.error("File ini tidak bisa dibaca sebagai gambar. Coba foto lain.")
        return

    st.image(gambar, width=360)
    skor = prediksi(gambar)
    terpilih = int(np.argmax(skor))

    if skor[terpilih] < BATAS_YAKIN:
        st.warning("Kurang yakin, coba foto ulang dengan latar polos dan cahaya terang.")
    else:
        st.subheader(f"{KELAS[terpilih]['nama']} ({skor[terpilih]:.1%})")
        kartu_tempat(KELAS[terpilih])

    st.write("Persentase tiap kelas")
    for info, nilai in zip(KELAS, skor):
        st.progress(float(nilai), text=f"{info['nama']}: {nilai:.1%}")


def tab_performa():
    st.write("Hasil pada 1.080 gambar test.")
    st.table(
        [
            {"Metrik": "Akurasi test", "MobileNetV2": "95,83%", "ResNet50": "96,39%"},
            {"Metrik": "Macro F1", "MobileNetV2": "0,9583", "ResNet50": "0,9639"},
            {"Metrik": "Val loss terbaik", "MobileNetV2": "0,0995", "ResNet50": "0,1121"},
        ]
    )
    st.write(
        "Aplikasi memakai MobileNetV2: val loss lebih rendah, selisih akurasi test "
        "hanya 6 gambar, dan modelnya jauh lebih ringan."
    )
    for nama, file in [("MobileNetV2", "mobilenetv2_cm_v2.png"),
                       ("ResNet50", "resnet50_cm_v2.png")]:
        st.image(str(FOLDER / "hasil" / file), caption=f"Confusion matrix {nama}")


st.set_page_config(page_title="EcoSort AI", page_icon="♻️")

with st.sidebar:
    st.header("Tiga kelas sampah")
    for info in KELAS:
        st.markdown(f"**{info['ikon']} {info['nama']}**  \nContoh: {info['contoh']}")
    st.caption("Hasil bisa keliru, terutama untuk foto ramai atau gelap.")

st.title("EcoSort AI")
st.write("Foto satu benda dengan latar polos, lalu lihat tempat buangnya.")

klasifikasi, performa = st.tabs(["Klasifikasi", "Performa model"])
with klasifikasi:
    tab_klasifikasi()
with performa:
    tab_performa()