# FishVision

Aplikasi klasifikasi gambar ikan menggunakan Vision Transformer (ViT-B/16)
dengan visualisasi Attention Rollout.

## Kelas
- Cakalang
- Layang
- Tongkol

## Struktur proyek
- `app.py`, `pages/`, `src/`: aplikasi Streamlit.
- `model/`: konfigurasi kelas dan lokasi checkpoint model.
- `data/`: ringkasan eksperimen dan data evaluasi yang digunakan aplikasi.
- `research/`: notebook, metodologi, evaluasi, deskripsi dataset, dan gambar penelitian.
- `assets/`: aset visual aplikasi.

## Menjalankan secara lokal

1. Buat virtual environment.
2. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

3. Tempatkan checkpoint terverifikasi sebagai `model/vit_b16_ikan.pth`.
4. Jalankan:

   ```bash
   streamlit run app.py
   ```

Periksa `model/README.md` untuk catatan checkpoint. File model besar tidak
disertakan dalam paket struktur ini.

## Hasil evaluasi

Ringkasan evaluasi yang disediakan pada `data/experiment_summary.json` mencatat
Accuracy 97,06% dan Macro-F1 95,89% pada 34 data uji. Lihat
`research/evaluation/evaluation_report.md` untuk konteks dan keterbatasannya.

## Reproducibility dan etika data

Lihat folder `research/` untuk dokumentasi penelitian. Dataset mentah tidak
disertakan. Pastikan sumber dan izin penggunaan gambar online dicantumkan.
