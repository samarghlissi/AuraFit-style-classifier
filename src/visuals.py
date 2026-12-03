# src/visuals.py  (sans OpenCV)
import os, sys, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import canny
from sklearn.cluster import KMeans
from src.extract_features import extract_features_from_image, IMG_SIZE

# ============ RÉGLAGES : modifiez ici ============
SUBSET = "test"          # "test" ou "train"
CHOICES = {
    # "classe": "nom_du_fichier.jpg",   <- choisir une photo précise
    # "minimaliste": "minimaliste_0012.jpg",
    # "formel_chic": "formel_chic_0005.jpg",
}
RANDOM_PICK = True      # True = photo au hasard pour les classes non choisies
SEED = 7                 # changez ce nombre pour tirer d'autres photos au hasard
INDEX = 0                # sinon : 0 = 1re photo, 1 = 2e photo, 2 = 3e photo...
# =================================================

DIR = ROOT / "data" / "split" / SUBSET
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)
random.seed(SEED)

try:
    bundle = joblib.load(OUT / "style_classifier.joblib")
except Exception:
    bundle = None


def pick(cls):
    folder = DIR / cls
    if cls in CHOICES:
        return folder / CHOICES[cls]
    files = sorted(folder.glob("*.jpg"))
    if RANDOM_PICK:
        return random.choice(files)
    return files[min(INDEX, len(files) - 1)]


def palette_bar(img, k=4):
    px = img.reshape(-1, 3)[::8].astype(float)
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(px)
    share = np.bincount(km.labels_, minlength=k) / len(km.labels_)
    bar = np.zeros((40, 256, 3), dtype=np.uint8)
    x = 0
    for idx in np.argsort(-share):
        w = max(1, int(share[idx] * 256))
        bar[:, x:x + w] = km.cluster_centers_[idx].astype(np.uint8)
        x += w
    return bar


def predict(img):
    if bundle is None:
        return None
    m = IMG_SIZE // 8
    crop = img[m:-m, m:-m]
    X = pd.DataFrame([extract_features_from_image(crop)])[bundle["columns"]]
    proba = bundle["model"].predict_proba(X)[0]
    return bundle["encoder"].classes_[proba.argmax()], proba.max()


classes = sorted(d.name for d in DIR.iterdir() if d.is_dir())
fig, axes = plt.subplots(len(classes), 3, figsize=(11, 3.6 * len(classes)))

for row, cls in enumerate(classes):
    path = pick(cls)
    img = np.asarray(Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    edges = canny(rgb2gray(img), sigma=2)

    axes[row, 0].imshow(img)
    axes[row, 0].set_ylabel(cls, fontsize=13, fontweight="bold")
    axes[row, 1].imshow(edges, cmap="gray")
    axes[row, 2].imshow(palette_bar(img))

    pred = predict(img)
    if pred:
        axes[row, 2].set_xlabel(f"Prédit : {pred[0]} ({pred[1] * 100:.0f} %)", fontsize=11)
    print(f"{cls:20} -> {path.name}")

    if row == 0:
        axes[row, 0].set_title("Original", fontsize=13)
        axes[row, 1].set_title("Contours", fontsize=13)
        axes[row, 2].set_title("Palette dominante", fontsize=13)
    for a in axes[row]:
        a.set_xticks([]); a.set_yticks([])

plt.tight_layout()
plt.savefig(OUT / "visual_examples.png", dpi=150)
print("Sauvegardé :", OUT / "visual_examples.png")
