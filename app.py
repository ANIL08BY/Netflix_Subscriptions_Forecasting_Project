import os
import glob
import joblib
import kagglehub
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from huggingface_hub import hf_hub_download
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.models import load_model

# Sayfa yapılandırmasını ayarlıyoruz
st.set_page_config(page_title="Netflix Subscriptions Forecasting", page_icon="🎬", layout="wide")

HF_REPO_ID = "Anl08By/Netflix_Subscriptions_Forecasting_Project"
SUBFOLDER = "saved_models_netflix"


# 1.5 * IQR sınırlarına göre büyüme şoklarını baskılayan fonksiyon
def iqr_baskila(seri):
    q1 = seri.quantile(0.25)
    q3 = seri.quantile(0.75)
    iqr = q3 - q1
    return seri.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)


# Hugging Face Hub üzerinden model dosyasını indiren yardımcı fonksiyon
def hf_dosya_indir(filename):
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{SUBFOLDER}/{filename}")


# Netflix çeyreklik abone verisini yükleyip özellik mühendisliği adımlarını uyguluyoruz
@st.cache_data(show_spinner="Netflix abone verileri yükleniyor...")
def veriyi_yukle():
    dataset_path = kagglehub.dataset_download("sureshmuthusamy001p/netflix-customer-subscription")
    csv_file = glob.glob(os.path.join(dataset_path, "*.csv"))[0]
    df = pd.read_csv(csv_file)

    if df["Subscribers"].dtype == "object":
        df["Subscribers"] = df["Subscribers"].astype(str).str.replace(",", "").astype(float)

    df["Date"] = pd.to_datetime(df["Time Period"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.ffill().bfill()

    # Abonelik ekonomisi özellik mühendisliği sütunları
    df["Subscribers_M"] = df["Subscribers"] / 1e6
    df["Net_Additions_M"] = df["Subscribers_M"].diff().fillna(0)
    df["QoQ_Growth_Pct"] = (df["Subscribers"].pct_change() * 100).fillna(0)
    df["Quarter"] = df["Date"].dt.quarter
    df["MA_4"] = df["Subscribers_M"].rolling(4).mean().bfill()

    # Büyüme şoku değişkenlerine IQR baskılama
    df["Net_Additions_Clean"] = iqr_baskila(df["Net_Additions_M"])
    df["QoQ_Growth_Clean"] = iqr_baskila(df["QoQ_Growth_Pct"])

    return df


# Hugging Face Hub üzerinden eğitilmiş modelleri belleğe yüklüyoruz
@st.cache_resource(show_spinner="Modeller Hugging Face Hub üzerinden yükleniyor...")
def modelleri_yukle(df):
    train_df = df.iloc[:-6]

    try:
        arima_test = joblib.load(hf_dosya_indir("arima_test_model.pkl"))
        sarimax_test = joblib.load(hf_dosya_indir("sarimax_test_model.pkl"))
        sarimax_full = joblib.load(hf_dosya_indir("sarimax_full_model.pkl"))
    except Exception:
        arima_test = ARIMA(train_df["Subscribers"], order=(1, 1, 1)).fit()
        sarimax_test = sm.tsa.statespace.SARIMAX(
            train_df["Subscribers"], order=(1, 1, 1), seasonal_order=(1, 1, 0, 4)
        ).fit(disp=False)
        sarimax_full = sm.tsa.statespace.SARIMAX(
            df["Subscribers"], order=(1, 1, 1), seasonal_order=(1, 1, 0, 4)
        ).fit(disp=False)

    try:
        scaler = joblib.load(hf_dosya_indir("minmax_scaler.pkl"))
    except Exception:
        scaler = MinMaxScaler().fit(train_df[["Subscribers"]])

    lstm_path = hf_dosya_indir("lstm_model.keras")
    lstm_model = load_model(lstm_path, compile=False)

    return arima_test, sarimax_test, sarimax_full, scaler, lstm_model


df = veriyi_yukle()
arima_test, sarimax_test, sarimax_full, sc, lstm_model = modelleri_yukle(df)

# Başlık ve bilgi alanı
st.title("🎬 Netflix Quarterly Subscriptions Forecasting — SARIMAX, ARIMA & LSTM")
st.markdown(
    f"**Veri Seti:** Kaggle (`sureshmuthusamy001p/netflix-customer-subscription`) | "
    f"**Model Havuzu:** [Hugging Face (`{HF_REPO_ID}`)](https://huggingface.co/{HF_REPO_ID})"
)

# Yan menü kontrolleri
st.sidebar.header("⚙️ Çeyreklik Tahmin Ayarları")
forecast_quarters = st.sidebar.slider("Gelecek Çeyrek Sayısı (SARIMAX)", min_value=2, max_value=16, value=8, step=1)

st.sidebar.divider()
st.sidebar.subheader("🤖 LSTM Sonraki Çeyrek Simülatörü")
last_subs_m = float(df["Subscribers_M"].iloc[-1])
custom_subs_m = st.sidebar.number_input("Mevcut Çeyrek Abone (Milyon)", min_value=10.0, value=round(last_subs_m, 2), step=1.0)
scaled_in = sc.transform(np.array([[custom_subs_m * 1e6]])).reshape(1, 1, 1)
next_q_subs_m = float(sc.inverse_transform(lstm_model.predict(scaled_in, verbose=0))[0, 0]) / 1e6
st.sidebar.metric("LSTM Sonraki Çeyrek Tahmini", f"{next_q_subs_m:.2f}M", f"{next_q_subs_m - custom_subs_m:+.2f}M")

# Üst KPI kartları
k1, k2, k3, k4 = st.columns(4)
k1.metric("Son Çeyrek Küresel Abone", f"{last_subs_m:.2f}M", f"{df['Net_Additions_M'].iloc[-1]:+.2f}M")
k2.metric("Son Çeyrek Büyüme (QoQ)", f"%{df['QoQ_Growth_Pct'].iloc[-1]:.2f}")
k3.metric("Yıllık Ortalama (MA_4)", f"{df['MA_4'].iloc[-1]:.2f}M")
k4.metric("Toplam Çeyrek Dönem", f"{len(df)} Çeyrek")

tab1, tab2, tab3 = st.tabs(["🔮 Gelecek Çeyrek Tahmini", "📊 Model Karşılaştırması (Test)", "📈 Büyüme & Mevsimsellik Analizi"])

with tab1:
    st.subheader(f"Gelecek {forecast_quarters} Çeyrek Küresel Abone Projeksiyonu (SARIMAX)")
    future_preds = np.asarray(sarimax_full.forecast(forecast_quarters))
    future_dates = pd.date_range(start=df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=forecast_quarters, freq="QS")

    fig_fut = go.Figure()
    fig_fut.add_trace(go.Scatter(x=df["Date"], y=df["Subscribers_M"], mode="lines+markers", name="Gerçekleşen Abone (M)", line=dict(color="#221f1f", width=2)))
    fig_fut.add_trace(go.Scatter(x=future_dates, y=future_preds / 1e6, mode="lines+markers", name="SARIMAX Tahmini (M)", line=dict(color="#e50914", width=3)))
    fig_fut.update_layout(xaxis_title="Çeyrek Dönem", yaxis_title="Abone Sayısı (Milyon)", hovermode="x unified")
    st.plotly_chart(fig_fut, use_container_width=True)

    fut_table = pd.DataFrame({
        "Tahmin Çeyreği": future_dates.strftime("%Y-%m-%d"),
        "Çeyrek": [f"{d.year} Q{d.quarter}" for d in future_dates],
        "Tahmin Edilen Abone": np.round(future_preds, 0).astype(int),
        "Tahmin (Milyon)": np.round(future_preds / 1e6, 2)
    })
    st.dataframe(fut_table, use_container_width=True)

with tab2:
    st.subheader("Son 6 Çeyrek Test Performansı: SARIMAX vs ARIMA vs LSTM")
    train_df = df.iloc[:-6]
    test_df = df.iloc[-6:]

    arima_p = np.asarray(arima_test.forecast(len(test_df)))
    sarimax_p = np.asarray(sarimax_test.forecast(len(test_df)))

    full_scaled = sc.transform(df[["Subscribers"]])
    x_test = full_scaled[len(train_df) - 1 : -1].reshape(-1, 1, 1)
    lstm_p = sc.inverse_transform(lstm_model.predict(x_test, verbose=0)).flatten()

    metrics_df = pd.DataFrame({
        "Model": ["ARIMA(1,1,1)", "SARIMAX(1,1,1)(1,1,0,4)", "LSTM (1-Çeyrek Adımlı)"],
        "RMSE (Milyon)": [
            np.sqrt(mean_squared_error(test_df["Subscribers"], arima_p)) / 1e6,
            np.sqrt(mean_squared_error(test_df["Subscribers"], sarimax_p)) / 1e6,
            np.sqrt(mean_squared_error(test_df["Subscribers"], lstm_p)) / 1e6
        ],
        "MAE (Milyon)": [
            mean_absolute_error(test_df["Subscribers"], arima_p) / 1e6,
            mean_absolute_error(test_df["Subscribers"], sarimax_p) / 1e6,
            mean_absolute_error(test_df["Subscribers"], lstm_p) / 1e6
        ],
        "MAPE (%)": [
            mean_absolute_percentage_error(test_df["Subscribers"], arima_p) * 100,
            mean_absolute_percentage_error(test_df["Subscribers"], sarimax_p) * 100,
            mean_absolute_percentage_error(test_df["Subscribers"], lstm_p) * 100
        ]
    })
    st.dataframe(metrics_df.style.format({"RMSE (Milyon)": "{:.2f}M", "MAE (Milyon)": "{:.2f}M", "MAPE (%)": "{:.2f}%"}), use_container_width=True)

    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Subscribers_M"], mode="lines+markers", name="Gerçek Abone (M)", line=dict(color="black", width=3)))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=sarimax_p / 1e6, mode="lines+markers", name="SARIMAX", line=dict(color="#2a9d8f", width=2)))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=arima_p / 1e6, mode="lines+markers", name="ARIMA(1,1,1)", line=dict(color="#f4a261", dash="dash")))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=lstm_p / 1e6, mode="lines+markers", name="LSTM", line=dict(color="#4361ee")))
    fig_cmp.update_layout(xaxis_title="Çeyrek Tarih", yaxis_title="Abone Sayısı (Milyon)", hovermode="x unified")
    st.plotly_chart(fig_cmp, use_container_width=True)

with tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Çeyreklik Net Yeni Abone Kazanımı (Milyon)")
        fig_net = px.bar(df.iloc[1:], x="Date", y="Net_Additions_M", color="Net_Additions_M", color_continuous_scale="Reds")
        st.plotly_chart(fig_net, use_container_width=True)
    with col_b:
        st.subheader("Çeyrek Dönemlere (Q1–Q4) Göre Ortalama Kazanım")
        q_avg = df.iloc[1:].groupby("Quarter", as_index=False)["Net_Additions_M"].mean()
        fig_q = px.bar(q_avg, x="Quarter", y="Net_Additions_M", color="Net_Additions_M", color_continuous_scale="Reds")
        st.plotly_chart(fig_q, use_container_width=True)

    st.dataframe(df.tail(12), use_container_width=True)
