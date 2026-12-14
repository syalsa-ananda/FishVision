# Laporan Evaluasi Model

Angka berikut disalin dari `data/experiment_summary.json` pada paket proyek
yang diaudit. Pastikan kembali terhadap notebook final sebelum publikasi.

| Metrik | Hasil |
|---|---:|
| Jumlah data uji | 34 |
| Accuracy | 97,06% |
| Macro-Precision | 97,92% |
| Macro-Recall | 94,44% |
| Macro-F1 | 95,89% |
| Balanced Accuracy | 94,44% |
| Test Loss | 0,09369 |

## F1-score per kelas
- Cakalang: 90,91%
- Layang: 100,00%
- Tongkol: 96,77%

Cross-validation tidak memiliki nilai pada ringkasan (`null`), sehingga jangan
menyatakan hasil CV telah diperoleh. Jelaskan ukuran test set yang kecil dan
keterbatasan evaluasi secara transparan.

Simpan confusion matrix, classification report, dan analisis kesalahan yang
sudah diverifikasi di folder ini atau `research/figures/`.
