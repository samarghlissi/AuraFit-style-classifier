import os, hashlib
from pathlib import Path
import pandas as pd
os.chdir(Path(__file__).resolve().parent.parent)

tr = pd.read_csv("data/processed/features_train.csv")
te = pd.read_csv("data/processed/features_test.csv")

# 1. Mêmes noms de fichiers en train et en test ?
names_tr = {Path(p).name for p in tr["path"]}
names_te = {Path(p).name for p in te["path"]}
print("Noms de fichiers communs :", len(names_tr & names_te), "/", len(names_te))

# 2. Mêmes contenus exacts (octet par octet) ?
def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()

h_tr = {md5(p) for p in tr["path"] if Path(p).exists()}
n = sum(md5(p) in h_tr for p in te["path"] if Path(p).exists())
print("Images de test identiques à une image de train :", n, "/", len(te))

# 3. Mêmes lignes de features ?
cols = [c for c in tr.columns if c not in ("path", "label")]
merged = te[cols].round(6).merge(tr[cols].round(6).drop_duplicates(), how="inner")
print("Lignes de features identiques :", len(merged), "/", len(te))