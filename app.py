import os
import pickle
import datetime
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Plastic Waste Regression Predictor — Kelompok 6",
    page_icon="♻️",
    layout="wide",
)

def train_fallback_artifact():
    df = pd.read_csv("environmental_impact_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Time_Index"] = (df["Date"] - df["Date"].min()).dt.days
    df["Pop_k"] = df["Population_Affected"] / 1000.0
    tr = df[df["Year"] <= 2022].copy()
    te = df[df["Year"] == 2023].copy()
    y_tr, y_te = tr["Plastic_Waste_Tons"], te["Plastic_Waste_Tons"]
    mlr_feats = [
        "Pop_k", "Waste_Collected_Tons", "Burned_Waste_Tons",
        "Illegal_Dumping_Cases", "Plastic_Bans_Enforced",
        "Awareness_Campaigns", "Monitoring_Stations",
        "Government_Interventions", "Time_Index",
    ]
    slr = LinearRegression().fit(tr[["Pop_k"]], y_tr)
    mlr = LinearRegression().fit(tr[mlr_feats], y_tr)
    poly2 = Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("lr", LinearRegression())]).fit(tr[["Pop_k"]], y_tr)
    poly3 = Pipeline([("poly", PolynomialFeatures(degree=3, include_bias=False)), ("lr", LinearRegression())]).fit(tr[["Pop_k"]], y_tr)

    def eval_reg(name, yt_tr, yp_tr, yt_te, yp_te):
        mse_te = mean_squared_error(yt_te, yp_te)
        return {
            "Model": name,
            "Train R²": r2_score(yt_tr, yp_tr),
            "Train RMSE": float(np.sqrt(mean_squared_error(yt_tr, yp_tr))),
            "Test MAE": mean_absolute_error(yt_te, yp_te),
            "Test MSE": mse_te,
            "Test RMSE": float(np.sqrt(mse_te)),
            "Test R²": r2_score(yt_te, yp_te),
        }

    reg_eval = [
        eval_reg("Baseline (Rata-rata Latih)", y_tr, np.full(len(y_tr), y_tr.mean()), y_te, np.full(len(y_te), y_tr.mean())),
        eval_reg("Simple Linear Regression (Pop_k)", y_tr, slr.predict(tr[["Pop_k"]]), y_te, slr.predict(te[["Pop_k"]])),
        eval_reg("Multiple Linear Regression (9 prediktor)", y_tr, mlr.predict(tr[mlr_feats]), y_te, mlr.predict(te[mlr_feats])),
        eval_reg("Polynomial Regression Orde 2", y_tr, poly2.predict(tr[["Pop_k"]]), y_te, poly2.predict(te[["Pop_k"]])),
        eval_reg("Polynomial Regression Orde 3", y_tr, poly3.predict(tr[["Pop_k"]]), y_te, poly3.predict(te[["Pop_k"]])),
    ]
    poly_deg = []
    for d in range(1, 9):
        m_deg = Pipeline([("poly", PolynomialFeatures(degree=d, include_bias=False)), ("sc", StandardScaler()), ("lr", LinearRegression())]).fit(tr[["Pop_k"]], y_tr)
        poly_deg.append({"Orde": d, "R² Latih": r2_score(y_tr, m_deg.predict(tr[["Pop_k"]])), "R² Uji": r2_score(y_te, m_deg.predict(te[["Pop_k"]]))})
    defaults = {c: float(df[c].median()) for c in mlr_feats}
    defaults["Time_Index"] = int(df["Time_Index"].max())
    return {
        "model_slr": slr, "model_mlr": mlr, "model_poly2": poly2, "model_poly3": poly3,
        "mlr_feats": mlr_feats, "baseline_mean": float(y_tr.mean()),
        "historical_monthly_mean": 2017.48, "iqr_upper_bound": 5209.70,
        "date_min": str(df["Date"].min().date()), "defaults": defaults,
        "reg_eval": reg_eval, "poly_deg": poly_deg,
    }

@st.cache_resource
def load_artifact():
    if os.path.exists("model.pkl"):
        try:
            with open("model.pkl", "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return train_fallback_artifact()

art = load_artifact()

st.title("♻️ Plastic Waste Generation Predictor (Regression — AQ8)")
st.caption("Kelompok 6 — Environmental Indicators Analysis | Linear & Polynomial Regression (Week 13 Evaluation & Deployment)")

tab_pred, tab_eval = st.tabs(["🔮 Prediksi Timbulan Plastik", "📊 Evaluasi & Model Fit"])

with tab_pred:
    model_choice = st.selectbox(
        "Pilih Model Regresi",
        [
            "Multiple Linear Regression (9 prediktor)",
            "Simple Linear Regression (Pop_k)",
            "Polynomial Regression Orde 2 (Pop_k)",
            "Polynomial Regression Orde 3 (Pop_k)",
        ],
    )

    d = art["defaults"]
    date_min = datetime.date.fromisoformat(art["date_min"])

    st.subheader("Input Variabel Prediktor")
    c1, c2, c3 = st.columns(3)
    with c1:
        pop_affected = st.number_input("Population Affected (jiwa)", 0, 200000, int(round(d["Pop_k"] * 1000)))
        pop_k = pop_affected / 1000.0
        obs_date = st.date_input("Tanggal Pencatatan", value=datetime.date(2024, 1, 15), min_value=date_min)
        time_index = (obs_date - date_min).days
        plastic_ban = st.selectbox("Plastic Bans Enforced", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
    with c2:
        waste_collected = st.number_input("Waste Collected (Tons)", 0.0, 15000.0, float(round(d["Waste_Collected_Tons"], 2)))
        burned_waste = st.number_input("Burned Waste (Tons)", 0.0, 10000.0, float(round(d["Burned_Waste_Tons"], 2)))
        illegal_dumping = st.number_input("Illegal Dumping Cases", 0, 20, int(round(d["Illegal_Dumping_Cases"])))
    with c3:
        awareness = st.slider("Awareness Campaigns", 0, 20, int(round(d["Awareness_Campaigns"])))
        monitoring = st.slider("Monitoring Stations", 1, 60, int(round(d["Monitoring_Stations"])))
        gov_interventions = st.slider("Government Interventions", 0, 15, int(round(d["Government_Interventions"])))

    row_dict = {
        "Pop_k": pop_k,
        "Waste_Collected_Tons": waste_collected,
        "Burned_Waste_Tons": burned_waste,
        "Illegal_Dumping_Cases": illegal_dumping,
        "Plastic_Bans_Enforced": plastic_ban,
        "Awareness_Campaigns": awareness,
        "Monitoring_Stations": monitoring,
        "Government_Interventions": gov_interventions,
        "Time_Index": time_index,
    }

    if st.button("Prediksi Timbulan Sampah Plastik", type="primary"):
        if "Multiple" in model_choice:
            X_in = pd.DataFrame([row_dict])[art["mlr_feats"]]
            pred = float(art["model_mlr"].predict(X_in)[0])
        elif "Simple" in model_choice:
            X_in = pd.DataFrame([{"Pop_k": pop_k}])
            pred = float(art["model_slr"].predict(X_in)[0])
        elif "Orde 2" in model_choice:
            X_in = pd.DataFrame([{"Pop_k": pop_k}])
            pred = float(art["model_poly2"].predict(X_in)[0])
        else:
            X_in = pd.DataFrame([{"Pop_k": pop_k}])
            pred = float(art["model_poly3"].predict(X_in)[0])

        baseline = art["baseline_mean"]
        buffer_cap = art["historical_monthly_mean"] * 1.10

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediksi Model", f"{pred:,.2f} ton")
        m2.metric("Acuan Rata-rata Latih", f"{baseline:,.2f} ton", delta=f"{pred - baseline:+,.2f} ton")
        m3.metric("Rekomendasi Kapasitas (+10% buffer)", f"{buffer_cap:,.2f} ton")

        st.warning(
            "Catatan Bisnis (Bab IV F.3 & VI.D): Seluruh model regresi memiliki R² uji negatif (-0,0027 s.d. -0,0095) "
            "dan RMSE ~1.475–1.480 ton, sedikit lebih buruk daripada baseline rata-rata. "
            "Untuk perencanaan kapasitas nyata, gunakan rata-rata historis (2.017,48 ton/catatan) + cadangan 10%."
        )

with tab_eval:
    st.subheader("Evaluasi Model Regresi (Train 2020–2022 vs Test 2023)")
    eval_df = pd.DataFrame(art["reg_eval"])
    st.dataframe(eval_df.style.format({
        "Train R²": "{:.4f}", "Train RMSE": "{:,.2f}",
        "Test MAE": "{:,.2f}", "Test MSE": "{:,.2f}",
        "Test RMSE": "{:,.2f}", "Test R²": "{:.4f}",
    }), use_container_width=True)

    st.subheader("Kurva Underfitting vs Overfitting (R² Latih vs R² Uji per Orde Polynomial)")
    pd_df = pd.DataFrame(art["poly_deg"]).set_index("Orde")
    st.line_chart(pd_df[["R² Latih", "R² Uji"]])

    st.markdown("""
    ### Interpretasi Model Fit (Underfit / Overfit / Good Fit)
    - **Underfitting (Orde 1–3 & Multiple Linear Regression):** Nilai `R²` latih mendekati nol (`0,0004`–`0,0021`) dan `R²` uji bernilai negatif (`-0,0027` s.d. `-0,0095`), dengan `MAE` sekitar `1.102`–`1.111` ton dan `RMSE` sekitar `1.475`–`1.480` ton. Penyebabnya bukan kurangnya kompleksitas model, melainkan fitur prediktor dalam dataset memang hampir independen terhadap target (`|r| <= 0,048`).
    - **Tendensi Overfitting Noise (Orde 4–8):** Saat orde polinomial dinaikkan hingga 8, `R²` latih merangkak naik dari `0,0004` menjadi `0,0033`, sementara `R²` uji justru makin turun ke `-0,0037`. Menambah kompleksitas hanya membuat model menghafal *noise* data latih.
    """)
