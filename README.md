# Dashboard Retensi & Performa Distribusi Polis Asuransi

**Disusun oleh: Muhammad Zidane Alhalita**

Dashboard interaktif (Python Dash) untuk memantau perpanjangan polis asuransi dan performa saluran distribusi: renewal rate, premi yang berisiko hilang, performa channel dan agen, model machine learning untuk memprediksi polis yang berpotensi lapse, serta simulasi kampanye retensi.

## Fitur (sesuai kebutuhan proyek)

| # | Kebutuhan | Di mana |
|---|-----------|---------|
| 1 | Kartu KPI: jumlah polis, total premi, renewal rate, premium at risk | Bagian atas, selalu tampil |
| 2 | Filter produk, wilayah, channel (+ periode jatuh tempo) | Bar filter di atas; ikut memengaruhi semua tab |
| 3 | Grafik portofolio: renewal rate per channel, wilayah, produk; tren bulanan; dampak kenaikan premi | Tab **Portofolio** |
| 4 | Leaderboard agen berdasarkan renewal rate dan premi | Tab **Leaderboard agen** |
| 5 | Model prediksi lapse: probabilitas per polis, ROC-AUC, feature importance | Tab **Model prediksi lapse** |
| 6 | Daftar polis berisiko tinggi + premi yang terancam (bisa diurutkan, dicari, diunduh CSV) | Tab **Polis berisiko tinggi** |
| 7 | Simulasi retensi (mis. hubungi 20% polis berisiko tertinggi) + estimasi premi terselamatkan | Tab **Simulasi retensi** |

## Hasil utama pada data (15.000 polis, jatuh tempo Jan 2024 – Jun 2026)

- Renewal rate portofolio **74,8%**; total premi **Rp 73,49 M**.
- Model: regresi logistik, **ROC-AUC 0,732** (CV 5-fold) dan **0,727** (data uji 25%), sesuai acuan sekitar 0,73. Gradient boosting sebagai pembanding mendapat 0,726, sehingga model yang lebih sederhana dipilih.
- Premium at risk menurut model **Rp 18,94 M**, nyaris sama dengan premi lapse aktual (Rp 18,93 M): probabilitasnya terkalibrasi baik.
- Faktor terkuat: **perubahan premi**, **lama menjadi nasabah**, **metode pembayaran**, **keluhan**, jumlah produk, dan apakah nasabah dihubungi sebelum renewal.
- Skenario default (hubungi 20% polis berisiko tertinggi, keberhasilan 32%, biaya Rp 250.000/kontak): sekitar **Rp 2,57 M premi terselamatkan**, net benefit sekitar **Rp 1,82 M**. Target ini memuat 42% premi yang benar-benar lapse (2,1× lebih efisien dari target acak).

## Struktur proyek

```
retention_dashboard/
├── app.py                     # aplikasi Dash (variabel `server` dipakai WSGI)
├── train_model.py             # latih model + hasilkan artefak
├── wsgi_pythonanywhere.py     # isi file WSGI untuk PythonAnywhere
├── requirements.txt           # dependensi untuk menjalankan dashboard
├── requirements-train.txt     # tambahan bila ingin melatih ulang model
├── data/proyek1_retention.csv # data sumber
├── artifacts/
│   ├── scored_policies.csv    # data + probabilitas lapse per polis
│   ├── metrics.json           # ROC-AUC, kurva ROC, feature importance, dll.
│   └── model.joblib           # model final untuk scoring polis baru
└── assets/style.css           # tampilan
```

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
python app.py
# buka http://127.0.0.1:8050
```

Artefak model sudah disertakan, jadi dashboard langsung jalan. Untuk melatih ulang (mis. data diganti):

```bash
pip install -r requirements-train.txt
python train_model.py
```

Jika folder `artifacts/` terhapus, `app.py` akan melatih ulang otomatis saat start (butuh scikit-learn).

## Deploy ke PythonAnywhere

1. **Upload zip.** Masuk ke PythonAnywhere → tab **Files** → *Upload a file* → pilih zip ini. Lalu buka **Consoles → Bash** dan jalankan:
   ```bash
   cd ~
   unzip Dashboard_Retensi_Polis_Muhammad_Zidane_Alhalita.zip
   ls retention_dashboard
   ```
2. **Pasang dependensi.** Dashboard hanya butuh `dash`, `plotly`, `pandas`, `numpy`. PythonAnywhere biasanya sudah menyediakan pandas, numpy, dan plotly, sehingga untuk akun gratis (kuota disk 512 MB) cara paling hemat adalah memasang Dash saja:
   ```bash
   pip3 install --user "dash>=2.18"
   ```
   (gunakan `pip3.12` / `pip3.13` dll. sesuai versi Python yang akan Anda pilih di langkah 3). Cek dulu versi paket yang tersedia dengan `pip3 list | grep -i -E "pandas|numpy|plotly"`; jika ada yang lebih lama dari yang disyaratkan di `requirements.txt`, jalankan `pip3 install --user -r ~/retention_dashboard/requirements.txt`.

   Alternatif bila kuota cukup (akun berbayar): virtualenv terpisah.
   ```bash
   mkvirtualenv --python=python3.12 dashenv
   pip install -r ~/retention_dashboard/requirements.txt
   ```
   Lalu isi kolom *Virtualenv* di tab Web dengan `/home/USERNAME/.virtualenvs/dashenv`.
3. **Buat web app.** Tab **Web** → *Add a new web app* → *Manual configuration* → pilih versi Python (3.10 atau lebih baru; samakan dengan yang dipakai saat `pip install`).
4. **Atur path.** Pada bagian *Code*, isi *Source code* dan *Working directory* dengan `/home/USERNAME/retention_dashboard`.
5. **Isi file WSGI.** Klik link *WSGI configuration file*, hapus seluruh isinya, tempel isi `wsgi_pythonanywhere.py`, dan ganti `YOUR_USERNAME` dengan username Anda. Simpan.
6. **Reload.** Klik tombol hijau **Reload** di tab Web, lalu buka `https://USERNAME.pythonanywhere.com`.

Jika halaman error, lihat *Error log* di tab Web. Penyebab tersering: username di file WSGI belum diganti, atau Dash belum terpasang pada versi Python yang dipilih. Akun gratis perlu menekan tombol *Run until 3 months from today* di tab Web secara berkala agar situs tetap aktif.

## Metodologi dan asumsi

- **Renewal rate** = polis diperpanjang ÷ polis jatuh tempo. KPI juga menampilkan versi berbobot premi.
- **Premium at risk** = Σ (probabilitas lapse × premi tahunan). Premi lapse aktual ditampilkan sebagai pembanding karena data bersifat historis.
- **Model**: target = lapse. Fitur: produk, wilayah, channel, metode bayar, usia, lama nasabah, jumlah produk, premi tahunan, perubahan premi, diskon, klaim, lama penyelesaian klaim, keluhan, dan apakah dihubungi sebelum renewal. ID agen tidak dipakai sebagai fitur.
- **Probabilitas per polis** adalah prediksi *out-of-fold* (5-fold CV): setiap polis diskor oleh model yang tidak pernah melihatnya saat dilatih, sehingga tidak bocor. ROC-AUC holdout dihitung pada 25% data uji; feature importance memakai permutation importance pada data uji.
- **Polis berisiko tinggi** = 20% probabilitas lapse tertinggi di seluruh portofolio (probabilitas ≥ 38,4%). Kolom *Faktor risiko* berbasis aturan sederhana (mis. kenaikan premi ≥10%, ada keluhan), **bukan** atribusi model.
- **Simulasi retensi**: premi terselamatkan = tingkat keberhasilan × premium at risk pada polis yang dihubungi. Nilai awal tingkat keberhasilan (32%) berasal dari estimasi data historis (penurunan relatif probabilitas lapse bila polis dihubungi). Estimasi ini **observasional**, bukan uji terkontrol, sehingga sebaiknya divalidasi lewat pilot. Biaya per kontak (default Rp 250.000, termasuk waktu agen dan insentif) adalah **asumsi** yang bisa diubah di dashboard.
- **Channel Digital** tidak memiliki agen (3.244 polis), sehingga tidak muncul pada leaderboard agen.
- Bulan terakhir (Jun 2026) hanya memuat sebagian bulan, sehingga jumlah polisnya lebih sedikit.
