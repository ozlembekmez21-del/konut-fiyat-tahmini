# Destek Vektör Regresyonu (SVR) ile Konut Fiyat Tahmini

## Proje Amacı
Konutların özelliklerine (metrekare, oda sayısı, konum vb.) bakarak satış fiyatını tahmin etmek.
Algoritma: **Destek Vektör Regresyonu (Support Vector Regression – SVR)**.

## Veri Seti
- **Kaynak:** <Kaggle/UCI bağlantısını buraya yaz>
- **Boyut:** <satır x sütun>
- **Hedef değişken:** <fiyat sütununun adı>
- Dosya: `data/konut.csv`

## Yapılan Adımlar
1. **Ön işleme:** Eksik değerler (sayısal: medyan, kategorik: en sık değer), kategorik değişkenler için One-Hot Encoding, `StandardScaler` ile ölçeklendirme.
2. **EDA:** Boyut, veri tipleri, istatistiksel özet; hedef dağılımı, korelasyon ısı haritası, dağılım grafiği.
3. **Model:** Veri önce %80 eğitim / %20 test olarak ayrıldı. Tüm ön işleme adımları `Pipeline` içinde olduğundan **veri sızıntısı yoktur**. `GridSearchCV` (5 katlı) ile `kernel`, `C`, `epsilon`, `gamma` ayarlandı.
4. **Değerlendirme:** R², MAE, RMSE.

## Sonuçlar
| Metrik | Değer |
|---|---|
| R² | <değer> |
| MAE | <değer> |
| RMSE | <değer> |
| En iyi parametreler | <değer> |

**Yorum:** <R² ve hata değerlerini 2-3 cümleyle yorumla.>

## Grafikler
![Hedef dağılımı](figures/01_hedef_dagilim.png)
![Korelasyon](figures/02_korelasyon.png)
![Dağılım](figures/03_dagilim_grafigi.png)
![Gerçek vs Tahmin](figures/04_gercek_vs_tahmin.png)

## Çalıştırma
```bash
pip install -r requirements.txt
python svr_konut_fiyat.py
```

## Dosya Yapısı
```
├── data/konut.csv
├── figures/
├── svr_konut_fiyat.py
├── requirements.txt
└── README.md
```
