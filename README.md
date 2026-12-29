---
license: mit
tags:
  - time-series
  - forecasting
  - netflix
  - subscriptions
  - sarimax
  - arima
  - lstm
  - streaming-analytics
  - streamlit
library_name: statsmodels
---

# 🎬 Netflix Subscriptions Forecasting — Quarterly Global Subscribers Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-netflix-subscriptions-forecasting-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-yellow)](https://huggingface.co/Anl08By/Netflix_Subscriptions_Forecasting_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Netflix_Subscriptions_Forecasting_Project)

Bu projede, **Netflix**'in çeyreklik (`Quarterly`) küresel ücretli abone verileri kullanılarak uçtan uca bir **Abonelik Ekonomisi Zaman Serileri Analizi ve Gelecek Çeyrek Abone Tahmini (Subscriptions Forecasting)** gerçekleştirilmiştir. Çeyreklik dönem kayıtlarından net yeni abone kazanımı ve yüzdesel büyüme hızı metrikleri türetilmiş, pandemi patlaması ve pazar doygunluğu şokları alan bilgisine uygun biçimde analiz edilmiş; **SARIMAX**, **ARIMA** ve **LSTM** modelleri eğitilerek canlı **Streamlit** uygulamasına dönüştürülmüştür.

---

## 🔗 Proje Bağlantıları

* 🚀 **Canlı Streamlit Uygulaması:** [https://anil-netflix-subscriptions-forecasting-project.streamlit.app/](https://anil-netflix-subscriptions-forecasting-project.streamlit.app/)
* 🤗 **Hugging Face Model Havuzu:** [https://huggingface.co/Anl08By/Netflix_Subscriptions_Forecasting_Project/tree/main](https://huggingface.co/Anl08By/Netflix_Subscriptions_Forecasting_Project/tree/main)
* 💻 **GitHub Deposu:** [https://github.com/ANIL08BY/Netflix_Subscriptions_Forecasting_Project](https://github.com/ANIL08BY/Netflix_Subscriptions_Forecasting_Project)
* 📊 **Kaggle Veri Seti:** [Netflix Customer Subscription (`sureshmuthusamy001p/netflix-customer-subscription`)](https://www.kaggle.com/datasets/sureshmuthusamy001p/netflix-customer-subscription)

---

## 🎯 Proje Özeti ve Metodoloji

1. **Veri Ön İşleme ve Takvim Hizalama:** `kagglehub` üzerinden doğrudan çekilen veri setinde `Time Period` sütunu `GG/AA/YYYY` (`dayfirst=True`) formatıyla `datetime` tipine çevrilerek kronolojik çeyrek dizisi oluşturulmuştur.
2. **Abonelik Ekonomisi Özellik Mühendisliği (Feature Engineering):**
   * `Subscribers_M`: Milyon (`M`) biriminde küresel ücretli abone sayısı.
   * `Net_Additions_M`: Bir önceki çeyreğe göre kazanılan/kaybedilen net yeni abone sayısı (Milyon).
   * `QoQ_Growth_Pct`: Çeyrekten çeyreğe (`Quarter-over-Quarter`) yüzdesel büyüme hızı (`%`).
   * `Quarter`: Kış/tatil (`Q1, Q4`) ile bahar/yaz (`Q2, Q3`) mevsimselliğini yakalayan takvim çeyreği (`1–4`).
   * `MA_4`: Yıllık (4 çeyreklik) hareketli ortalama abone sayısı.
3. **Alan Bilgisine Uygun Aykırı Değer (Outlier) Yönetimi:**
   * 4 çeyreklik mevsimsel diziyi (`period=4`) bozmamak için hiçbir çeyrek silinmemiş ve kümülatif `Subscribers` büyüme serisi korunmuştur.
   * 2020 COVID-19 kapanma patlaması (üst şok) ile 2022 pazar doygunluğu kaybının (alt şok) oluşturduğu `Net_Additions_M` ve `QoQ_Growth_Pct` uç değerlerine **1.5 * IQR Çeyreklik Baskılama (`clip`)** uygulanarak organik büyüme sınırları modellenmiştir.
4. **Çeyreklik Ayrıştırma ve Modelleme:** `period=4` çarpımsal ayrıştırma ve **ADF Durağanlık Testi** sonrasında son **6 çeyreklik (1.5 yıl)** test seti üzerinde:
   * `SARIMAX(1, 1, 1)(1, 1, 0, 4)` (Yıllık 4 çeyrek mevsimsel döngülü model)
   * `ARIMA(1, 1, 1)` (Mevsimsel olmayan temel model)
   * `Sequential LSTM` (1-çeyrek adımlı derin öğrenme modeli)
   `RMSE`, `MAE` ve `MAPE (%)` metrikleriyle karşılaştırılmış; hem uzun vadeli büyüme trendini hem de Q4/Q1 yüksek kazanım döngüsünü yakalayan **`SARIMAX`** ile gelecek çeyrek projeksiyonları üretilmiştir.

---

## 📦 Kaydedilen Model Dosyaları (Hugging Face Hub)

Eğitilen tüm modeller [Hugging Face Model Hub](https://huggingface.co/Anl08By/Netflix_Subscriptions_Forecasting_Project/tree/main) üzerinde barındırılmaktadır:

* `sarimax_full_model.pkl`: Tüm tarihsel çeyreklerle eğitilmiş nihai `SARIMAX(1,1,1)(1,1,0,4)` tahmin modeli.
* `sarimax_test_model.pkl`: Son 6 çeyrek doğrulaması için eğitilen `SARIMAX` modeli.
* `arima_test_model.pkl`: Karşılaştırma amaçlı eğitilen `ARIMA(1,1,1)` modeli.
* `minmax_scaler.pkl`: Eğitim çeyrekleri üzerinde fit edilmiş `MinMaxScaler` ölçekleyicisi.
* `lstm_model.keras`: Sonraki çeyrek abone tahmini yapan `Sequential LSTM` modeli.

---

## 🖥️ Streamlit Uygulaması Özellikleri

* **🔮 Dinamik Çeyreklik Abone Projeksiyonu:** Seçilebilir çeyrek sayısı (2 – 16 çeyrek / 4 yıla kadar) için `SARIMAX` küresel abone tahmini grafiği ve çeyrek bazlı projeksiyon tablosu.
* **🤖 LSTM Sonraki Çeyrek Simülatörü:** Mevcut çeyrek abone sayısına (Milyon) göre bir sonraki çeyrekte beklenen toplam abone ve net kazanımı hesaplayan etkileşimli araç.
* **📊 Model Karşılaştırma Sekmesi:** Son 6 çeyrekte gerçek abone sayıları ile `SARIMAX`, `ARIMA` ve `LSTM` modellerinin karşılaştırmalı performans tablosu ve grafiği.
* **📈 Büyüme ve Mevsimsellik Analizi:** Çeyreklik net yeni abone kazanımları (`Net_Additions_M`) ile `Q1–Q4` mevsimsel içerik lansman takvimi görselleştirmeleri.

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
# 1. Depoyu klonlayın
git clone https://github.com/ANIL08BY/Netflix_Subscriptions_Forecasting_Project.git
cd Netflix_Subscriptions_Forecasting_Project

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```

---

## 📁 Depo Yapısı

```text
Netflix_Subscriptions_Forecasting_Project/
├── app.py                                                  # Canlı Streamlit web uygulaması
├── Netflix_Subscriptions_Forecasting_Project_Solution.ipynb # Uçtan uca analiz ve modelleme Notebook'u
├── requirements.txt                                        # Python bağımlılıkları
├── .gitignore                                              # Git hariç tutma kuralları
└── README.md                                               # Proje dokümantasyonu
```