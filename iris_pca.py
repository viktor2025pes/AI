# Sun'iy intellekt asoslari - 18-mavzu
# PCA yordamida Iris ma'lumotlari o'lchamini kamaytirish
# Bajardi: Eraliyev Behruzbek (073-24 guruh)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Datasetni yuklash
iris = load_iris()
ustunlar = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

df = pd.DataFrame(iris.data, columns=ustunlar)
df["tur"] = [iris.target_names[i] for i in iris.target]

df.to_csv("iris_dataset.csv", index=False)

print("Talaba: Eraliyev Behruzbek, 073-24 guruh")
print("\nJadvaldagi dastlabki 5 ta qator:")
print(df.head())
print("\nO'lchami:", df.shape)
print("\nAsosiy statistika:")
print(df[ustunlar].describe().round(2))

# 2. Ma'lumotlarni standartlashtirish
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[ustunlar])

# 4 ta komponentaning barchasi bo'yicha dispersiya ulushi
pca_4 = PCA(n_components=4)
pca_4.fit(X_scaled)

# 3. 4 o'lchamdan 2 o'lchamga kamaytirish
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["tur"] = df["tur"]

pc1_foiz = pca.explained_variance_ratio_[0] * 100
pc2_foiz = pca.explained_variance_ratio_[1] * 100
jami_foiz = pc1_foiz + pc2_foiz

print("\nPCA natijalari:")
for i, r in enumerate(pca_4.explained_variance_ratio_):
    print(f"PC{i+1}: {r * 100:.2f}%")

print(f"\n2 ta komponenta saqlab qolgan ma'lumot: {jami_foiz:.2f}%")

print("\nKomponenta koeffitsiyentlari:")
komp_jadval = pd.DataFrame(pca.components_.T, index=ustunlar, columns=["PC1", "PC2"])
print(komp_jadval.round(3))

print("\n2D holatdagi dastlabki 5 ta qator:")
print(pca_df.head().round(3))

# 4. 2D grafik chizish
plt.figure(figsize=(8, 6))
ranglar = ["blue", "green", "red"]

for tur, rang in zip(iris.target_names, ranglar):
    qism = pca_df[pca_df["tur"] == tur]
    plt.scatter(qism["PC1"], qism["PC2"], color=rang, label=tur, s=50, alpha=0.8)

plt.title(f"Iris ma'lumotlari PCA orqali 2D ko'rinishda ({jami_foiz:.2f}%)")
plt.xlabel(f"PC1 ({pc1_foiz:.2f}%)")
plt.ylabel(f"PC2 ({pc2_foiz:.2f}%)")
plt.legend(title="Gul turlari")
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("pca_natija.png", dpi=150)

# 5. Dispersiya ulushi grafigi (Scree plot)
plt.figure(figsize=(7, 5))
nomlar = ["PC1", "PC2", "PC3", "PC4"]
ulushlar = pca_4.explained_variance_ratio_ * 100
yigindi = np.cumsum(ulushlar)

plt.bar(nomlar, ulushlar, color="steelblue", label="Har bir komponenta (%)")
plt.plot(nomlar, yigindi, color="red", marker="o", label="Umumiy yig'indi (%)")

plt.title("Komponentalar bo'yicha dispersiya ulushi")
plt.xlabel("Komponentalar")
plt.ylabel("Foiz (%)")
plt.ylim(0, 110)
plt.legend(loc="center right")
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("dispersiya_grafik.png", dpi=150)

print("\nGrafiklar pca_natija.png va dispersiya_grafik.png fayllariga saqlandi.")
