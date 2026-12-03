import pandas as pd
from sklearn.cluster import KMeans

dosya = "/workspaces/docker-hadoop/submit/wordcount_sonuc.txt"
df = pd.read_csv(dosya, sep="\t", names=["kelime", "adet"])
df["kelime"] = df["kelime"].astype(str)
df["uzunluk"] = df["kelime"].str.len()

# Kelime uzunluguna gore 3 grup etiketi olustur
def grup_belirle(u):
    if u <= 4:
        return "kisa"
    elif u <= 6:
        return "orta"
    return "uzun"

df["uzunluk_grubu"] = df["uzunluk"].apply(grup_belirle)

# K-Means ile 3 cluster'a ayir (kelime sayisi 3'ten azsa k'yi uyarla)
k_sayisi = min(3, len(df))
if k_sayisi >= 2:
    df["cluster"] = KMeans(n_clusters=k_sayisi, random_state=42, n_init=10).fit_predict(df[["adet", "uzunluk"]])
else:
    df["cluster"] = 0

print("Uzunluk grubu dagilimi:")
print(df["uzunluk_grubu"].value_counts())

print("\nDetay tablo:")
print(df.sort_values(["cluster", "uzunluk"], ascending=[True, False]).to_string(index=False))
