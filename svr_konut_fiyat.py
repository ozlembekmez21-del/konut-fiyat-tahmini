"""
Destek Vektör Regresyonu (SVR) ile Konut Fiyat Tahmini
------------------------------------------------------
Kriterler: 1) Ön işleme  2) EDA  3) Model eğitimi  4) Değerlendirme  5) GitHub düzeni

KULLANIM:
1) Veri setini data/ klasörüne koy (CSV).
2) Aşağıdaki AYARLAR bölümünü kendi veri setine göre düzenle (dosya adı, hedef sütun).
3) Çalıştır:  python svr_konut_fiyat.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ===================== AYARLAR (kendi veri setine göre değiştir) =====================
DATA_PATH = "data/konut.csv"   # veri seti dosya yolu
TARGET = "price"               # tahmin edilecek sütun (konut fiyatı)
DROP_COLS = []                 # kullanılmayacak sütunlar (ör. ["id", "ilan_no"])
TEST_SIZE = 0.2
RANDOM_STATE = 42
FIG_DIR = "figures"
# =====================================================================================

os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. VERİ YÜKLEME
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df = df.drop(columns=DROP_COLS, errors="ignore")
print("Boyut:", df.shape)
print("\nVeri tipleri:\n", df.dtypes)

# ---------------------------------------------------------------------------
# 2. KEŞİFÇİ VERİ ANALİZİ (EDA)
# ---------------------------------------------------------------------------
print("\nİlk 5 satır:\n", df.head())
print("\nİstatistiksel özet:\n", df.describe().T)
print("\nEksik değer sayıları:\n", df.isna().sum()[df.isna().sum() > 0])

df = df.dropna(subset=[TARGET])  # hedefi eksik olan satırlar atılır

# Grafik 1: Hedef değişken dağılımı
plt.figure(figsize=(7, 4))
sns.histplot(df[TARGET], bins=40, kde=True)
plt.title(f"{TARGET} Dağılımı")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_hedef_dagilim.png", dpi=150); plt.close()

# Grafik 2: Korelasyon ısı haritası (sayısal sütunlar)
num_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(9, 7))
sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Korelasyon Isı Haritası")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_korelasyon.png", dpi=150); plt.close()

# Grafik 3: Hedef ile en ilişkili sayısal değişkenin dağılım grafiği
corr_target = num_df.corr()[TARGET].drop(TARGET).abs().sort_values(ascending=False)
if len(corr_target) > 0:
    en_iyi = corr_target.index[0]
    plt.figure(figsize=(7, 4))
    sns.scatterplot(data=df, x=en_iyi, y=TARGET, alpha=0.5)
    plt.title(f"{en_iyi} - {TARGET} İlişkisi")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_dagilim_grafigi.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# 3. ÖN İŞLEME + MODEL EĞİTİMİ
# ---------------------------------------------------------------------------
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Önce train/test ayrımı -> veri sızıntısı (data leakage) önlenir.
# İmputer, scaler ve encoder SADECE eğitim verisine fit edilir (Pipeline sayesinde).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # eksik veri (NaN) doldurma
        ("scaler", StandardScaler()),                    # ölçeklendirme (SVR için şart)
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),  # kategorik kodlama
    ]), cat_cols),
])

# Hedef de ölçeklenir (SVR'da epsilon ve C değerlerinin anlamlı olması için)
model = TransformedTargetRegressor(
    regressor=Pipeline([("prep", preprocess), ("svr", SVR())]),
    transformer=StandardScaler(),
)

# Hiperparametre arama (yalnızca eğitim verisi üzerinde, 5 katlı çapraz doğrulama)
param_grid = {
    "regressor__svr__kernel": ["rbf", "linear"],
    "regressor__svr__C": [1, 10, 100],
    "regressor__svr__epsilon": [0.01, 0.1, 0.2],
    "regressor__svr__gamma": ["scale", "auto"],
}
grid = GridSearchCV(model, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)

print("\nEn iyi parametreler:", grid.best_params_)
print(f"CV R² (eğitim): {grid.best_score_:.4f}")
best = grid.best_estimator_

# ---------------------------------------------------------------------------
# 4. DEĞERLENDİRME
# ---------------------------------------------------------------------------
y_pred = best.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n=== TEST SONUÇLARI ===")
print(f"R²  : {r2:.4f}")
print(f"MAE : {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")

# Gerçek - tahmin grafiği
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--")
plt.xlabel("Gerçek Fiyat"); plt.ylabel("Tahmin Edilen Fiyat")
plt.title("Gerçek vs Tahmin (SVR)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/04_gercek_vs_tahmin.png", dpi=150); plt.close()

print(f"""
YORUM:
- R² = {r2:.2f}: model, fiyat değişiminin yaklaşık %{r2*100:.0f}'ini açıklıyor.
- MAE = {mae:,.0f}: tahminler ortalama bu kadar sapıyor.
- RMSE = {rmse:,.0f}: büyük hatalara daha duyarlı; MAE'den belirgin büyükse aykırı değerler var demektir.
""")
