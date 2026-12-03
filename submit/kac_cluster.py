import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

dosya = "/workspaces/docker-hadoop/submit/wordcount_sonuc.txt"
df = pd.read_csv(dosya, sep="\t", names=["kelime", "adet"])
df["kelime"] = df["kelime"].astype(str)
df["uzunluk"] = df["kelime"].str.len()

print(f"Toplam benzersiz kelime: {len(df)}\n")

max_k = min(6, len(df) - 1)

if max_k >= 2:
    X = StandardScaler().fit_transform(df[["adet", "uzunluk"]])

    en_iyi_k = 2
    en_iyi_skor = -1

    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiketler = model.fit_predict(X)
        skor = silhouette_score(X, etiketler)
        print(f"k = {k} -> Inertia: {model.inertia_:.2f} | Silhouette Skoru: {skor:.3f}")
        if skor > en_iyi_skor:
            en_iyi_skor = skor
            en_iyi_k = k

    print(f"\nOnerilen cluster sayisi (en yuksek silhouette): {en_iyi_k}")

    final_model = KMeans(n_clusters=en_iyi_k, random_state=42, n_init=10)
    df["cluster"] = final_model.fit_predict(X)

    print("\nHer cluster'daki kelime sayisi:")
    print(df["cluster"].value_counts().sort_index())

    print("\nKelimelerin cluster dagilimi:")
    print(df.sort_values(["cluster", "adet"], ascending=[True, False]).to_string(index=False))
else:
    print("Cluster sayisini olcmek icin en az 3 benzersiz kelime gerekiyor.")
