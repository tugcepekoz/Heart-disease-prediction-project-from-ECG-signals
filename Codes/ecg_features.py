
import numpy as np
import pandas as pd
from pathlib import Path


INPUT_FILE  = "ecg.csv"
OUTPUT_FILE = "ecg_features.csv"
FS = None  


def zero_crossing_rate(x):
    s = np.sign(x + 1e-12)
    return np.mean((s[:-1] * s[1:]) < 0)

def spectral_features(x, fs=None):
    N = len(x)
    X = np.fft.fft(x)
    mag = np.abs(X[:N // 2])  
    mag_sum = np.sum(mag) + 1e-12

    # power
    power = np.sum(mag ** 2)

    # Ortalama frekans 
    idx = np.arange(len(mag))
    mean_freq_idx = np.sum(idx * mag) / mag_sum

    # Baskın frekans 
    dom_idx = int(np.argmax(mag))

    # Spektral entropi
    p = mag / mag_sum
    spectral_entropy = -np.sum(p * np.log2(p + 1e-12))

    if fs is not None:
        mean_freq = mean_freq_idx * fs / N
        dom_freq = dom_idx * fs / N
    else:
        mean_freq = mean_freq_idx  
        dom_freq = dom_idx

    return power, mean_freq, dom_freq, spectral_entropy

def extract_features_one(x, fs=None):
    x = np.asarray(x, dtype=np.float64)

    mean_val   = np.mean(x)
    std_val    = np.std(x)
    rms_val    = np.sqrt(np.mean(x**2))
    median_val = np.median(x)
    max_val    = np.max(x)
    min_val    = np.min(x)
    ptp_val    = np.ptp(x)  
    zcr_val    = zero_crossing_rate(x)

    power, mean_freq, dom_freq, spec_ent = spectral_features(x, fs)

    return [
        mean_val, std_val, rms_val, median_val,
        max_val, min_val, ptp_val, zcr_val,
        power, mean_freq, dom_freq, spec_ent
    ]

print("Veri okunuyor...")
df = pd.read_csv(INPUT_FILE, header=None)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values.astype(int)

assert X.shape[1] == 140, f"Beklenen 140 örnek, bulundu: {X.shape[1]}"
print(f"Sinyal sayısı: {len(X)}, Sinyal uzunluğu: {X.shape[1]}")

print("Özellikler çıkarılıyor... (birkaç saniye sürebilir)")
features = np.vstack([extract_features_one(row, fs=FS) for row in X])

columns = [
    "mean", "std", "rms", "median", "max", "min", "ptp", "zcr",
    "power", "mean_freq", "dom_freq", "spectral_entropy"
]

features_df = pd.DataFrame(features, columns=columns)
features_df["label"] = y

features_df.to_csv(OUTPUT_FILE, index=False)
print(f" Özellikler başarıyla çıkarıldı → {OUTPUT_FILE}")
print(features_df.head())

print("\nSınıf dağılımı:")
print(features_df["label"].value_counts(normalize=True).rename("ratio").round(3))

import seaborn as sns
import matplotlib.pyplot as plt 

import seaborn as sns
corr = features_df.corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=False, cmap="coolwarm", linewidths=0.5)
plt.title("Özellikler Arası Korelasyon Matrisi", fontweight='bold')
plt.show()

