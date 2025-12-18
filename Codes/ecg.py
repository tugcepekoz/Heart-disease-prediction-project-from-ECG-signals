
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dataframe = pd.read_csv("ecg.csv", header=None)

normal_sample = dataframe[dataframe.iloc[:, -1] == 0].iloc[0, :-1].values
abnormal_sample = dataframe[dataframe.iloc[:, -1] == 1].iloc[0, :-1].values

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(normal_sample, color="tab:blue", linewidth=1.2)
plt.title("Normal EKG Sinyali", fontsize=12, fontweight='bold')
plt.xlabel("Örnek İndeksi (n)")
plt.ylabel("Genlik (normalize edilmiş)")
plt.grid(True, linestyle="--", linewidth=0.5)

plt.subplot(1, 2, 2)
plt.plot(abnormal_sample, color="tab:red", linewidth=1.2)
plt.title("Anormal EKG Sinyali", fontsize=12, fontweight='bold')
plt.xlabel("Örnek İndeksi (n)")
plt.ylabel("Genlik (normalize edilmiş)")
plt.grid(True, linestyle="--", linewidth=0.5)


plt.tight_layout()
plt.show()

df = pd.read_csv("ecg.csv", header=None)
labels = df.iloc[:, -1].value_counts()

plt.figure(figsize=(4,4))
plt.pie(labels, labels=["Anormal (1)", "Normal (0)"], autopct='%1.1f%%',
        colors=["tab:red", "tab:blue"], startangle=90)
plt.title("Veri Setindeki Sınıf Dağılımı", fontweight='bold')
plt.show()

