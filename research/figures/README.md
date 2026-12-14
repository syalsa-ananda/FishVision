# FishVision — Research Figures

Gambar-gambar ini diekstrak dari output yang memang tersimpan di notebook
`ViT_B16_Ikan_Kendari_Attention_Rollout.ipynb` yang diberikan.

## Isi
- `confusion_matrix_independent_test.png`: confusion matrix pengujian independen.
- `class_source_distribution.png`: distribusi citra berdasarkan kelas dan sumber.
- `training_loss.png`: kurva training loss.
- `training_validation_loss.png`: perbandingan training loss dan validation loss.
- `classwise_performance_independent_test.png`: precision, recall, dan F1-score per kelas.
- `misclassified_example_cakalang_as_tongkol.png`: contoh kesalahan klasifikasi.
- `attention_rollout_examples/`: tiga visualisasi Attention Rollout dari contoh yang ditampilkan notebook.

## Catatan interpretasi
Gambar Attention Rollout mengikuti judul yang tampil pada notebook: dua contoh
Cakalang terprediksi benar sebagai Cakalang dan satu contoh Cakalang yang
diprediksi sebagai Tongkol. Visualisasi ini menunjukkan area perhatian model,
bukan bukti kausal bahwa model menggunakan fitur biologis tertentu.

Tidak ditemukan grafik accuracy/loss terpisah untuk training dan validation
accuracy di output notebook yang diekstrak. Jangan mengklaim gambar tersebut
tersedia. Angka dan label pada gambar mengikuti output notebook; periksa kembali
sebelum digunakan dalam naskah final.
