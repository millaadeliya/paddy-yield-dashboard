# Dashboard Prediksi Hasil Panen Padi (versi 2)

Dashboard Streamlit untuk menjelajahi data panen padi, membandingkan LightGBM, DKL, TabM, dan TabDPT, membaca SHAP, dan mensimulasikan hasil panen. Menu ada di samping.

## Isi repo

- `app.py`: aplikasi utama
- `.streamlit/config.toml`: tema warna
- `requirements.txt`: daftar library (salin dari repo versi pertama)
- `hasil_notebook.json`: hasil dari notebook (salin dari repo versi pertama)

## Menjalankan

    pip install -r requirements.txt
    streamlit run app.py

Perlu Streamlit 1.36 atau lebih baru.

## Mengubah tampilan

Warna, ukuran, dan teks ada di BAGIAN 1 `app.py`. Susunan menu ada di BAGIAN 16.
