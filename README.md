# Plastic Waste Prediction — Linear & Polynomial Regression (Streamlit App)
**Kelompok 6 — IS388 Data Analysis Practicum (Week 13: Evaluation & Deployment)**

## Daftar File
- `train_model.ipynb` : Notebook pelatihan & evaluasi regresi (R², MAE, MSE, RMSE), analisis underfit/overfit orde 1–8, dan ekspor `model.pkl`.
- `model.pkl` : Model regresi terlatih (Simple, Multiple, Polynomial Orde 2 & 3).
- `app.py` : Aplikasi Streamlit interaktif untuk prediksi timbulan sampah plastik.
- `environmental_impact_data.csv` : Dataset proyek (3.000 baris, 20 kolom).
- `requirements.txt` : Daftar library Python.

## Cara Menjalankan di Lokal (Anaconda Prompt)
1. Masuk ke folder ini:
   ```bash
   cd path/ke/02_Regression_PlasticWaste
   ```
2. Install library:
   ```bash
   pip install -r requirements.txt
   ```
3. (Opsional) Jalankan ulang `train_model.ipynb` (*Run All*) di Jupyter Notebook untuk menghasilkan ulang `model.pkl`.
4. Jalankan Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Buka `http://localhost:8501` di browser.

## Cara Deploy ke Streamlit Community Cloud (Publik URL)
1. Upload seluruh isi folder ini ke repository GitHub baru.
2. Buka https://share.streamlit.io -> **Create app** -> pilih repo, branch `main`, file `app.py`.
3. Klik **Deploy!** dan salin URL publik ke laporan Week 13.
