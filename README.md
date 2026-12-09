# Destek Vektör Regresyonu (SVR) ile Konut Fiyat Tahmini

## Proje Amacı
Konutların özelliklerine (metrekare, oda sayısı, konum vb.) bakarak satış fiyatını tahmin etmek.
Algoritma: **Destek Vektör Regresyonu (Support Vector Regression – SVR)**.

## Veri Seti
- **Kaynak:** Simüle (yapay) veri, bkz. `veri_aciklamasi.txt` (gerçek veri kullanırsan kaynak linkini yaz)
- **Boyut:** 1500 satır x 10 sütun
- **Hedef değişken:** `fiyat`
- Dosya: `data/konut.csv`

## Yapılan Adımlar
1. **Ön işleme:** Eksik değerler (sayısal: medyan, kategorik: en sık değer), kategorik değişkenler için One-Hot Encoding, `StandardScaler` ile ölçeklendirme.
2. **EDA:** Boyut, veri tipleri, istatistiksel özet; hedef dağılımı, korelasyon ısı haritası, dağılım grafiği.
3. **Model:** Veri önce %80 eğitim / %20 test olarak ayrıldı. Tüm ön işleme adımları `Pipeline` içinde olduğundan **veri sızıntısı yoktur**. `GridSearchCV` (5 katlı) ile `kernel`, `C`, `epsilon`, `gamma` ayarlandı.
4. **Değerlendirme:** R², MAE, RMSE.

## Sonuçlar
| Metrik | Değer |
|---|---|
| R² | 0.9478 |
| MAE | 113.860 TL |
| RMSE | 158.303 TL |
| En iyi parametreler | kernel=rbf, C=10, epsilon=0.1, gamma=auto |

**Yorum:** Model test verisinde fiyat değişiminin yaklaşık %95'ini açıklıyor (R² = 0.95). Ortalama mutlak hata yaklaşık 114 bin TL, RMSE yaklaşık 158 bin TL; RMSE'nin MAE'den büyük olması bazı konutlarda daha yüksek sapmalar olduğunu gösteriyor. Eğitim (CV R² = 0.94) ve test skorları birbirine yakın olduğu için aşırı öğrenme gözlenmedi.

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
├── data/ (konut.csv, egitim.csv, test.csv)
├── sonuclar.txt
├── veri_aciklamasi.txt
├── figures/
├── svr_konut_fiyat.py
├── requirements.txt
└── README.md
```
