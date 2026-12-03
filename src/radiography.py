# src/radiography.py  (sans OpenCV)
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import canny
from sklearn.cluster import KMeans
from src.extract_features import extract_features_from_image, IMG_SIZE

# ================= RÉGLAGES : modifiez seulement ici =================
SUBSET = "test"          # "test" ou "train"
STYLE = "audacieux_motifs"    # nom du dossier de style (voir la liste affichée si erreur)
NUMERO =5         # 0 = 1re photo, 1 = 2e photo, 2 = 3e...
NOM_FICHIER = ""         # optionnel : nom exact d'une photo, ex. "8815848a....jpg"
# =====================================================================

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DARK, LIGHT, GOLD = "#1c1a1f", "#f3ede4", "#e9b44c"

# --- Recherche de la photo (insensible aux majuscules) ---
base = None
for d in ROOT.joinpath("data").iterdir():
    if d.name.lower() == "split":
        base = d
if base is None:
    sys.exit("Dossier data/split introuvable.")

subset_dir = next((d for d in base.iterdir() if d.name.lower() == SUBSET.lower()), None)
if subset_dir is None:
    sys.exit(f"Dossier '{SUBSET}' introuvable dans {base}")

styles = sorted(d.name for d in subset_dir.iterdir() if d.is_dir())
style_dir = next((d for d in subset_dir.iterdir()
                  if d.is_dir() and d.name.lower() == STYLE.lower()), None)
if style_dir is None:
    sys.exit(f"Style '{STYLE}' introuvable. Styles disponibles : {styles}")

photos = sorted(p for p in style_dir.iterdir() if p.suffix.lower() in EXTS)
if not photos:
    sys.exit(f"Aucune image dans {style_dir}")

if NOM_FICHIER:
    IMAGE = style_dir / NOM_FICHIER
    if not IMAGE.exists():
        sys.exit(f"Fichier introuvable : {IMAGE}")
else:
    if NUMERO >= len(photos):
        sys.exit(f"NUMERO trop grand : ce dossier contient {len(photos)} photos (0 à {len(photos) - 1}).")
    IMAGE = photos[NUMERO]

print("Style :", style_dir.name)
print("Photo utilisée :", IMAGE.name)

# --- Préparation ---
OUT = ROOT / "models" / "radiographie"
OUT.mkdir(parents=True, exist_ok=True)

pil = Image.open(IMAGE).convert("RGB")
big = np.asarray(pil.resize((512, 512)))
small = np.asarray(pil.resize((IMG_SIZE, IMG_SIZE)))
m = IMG_SIZE // 8
crop = small[m:-m, m:-m]          # même recadrage que dans extract_features.py

# 1. La tenue
Image.fromarray(big).save(OUT / "1_tenue.png")

# 2. Les contours
edges = canny(rgb2gray(big), sigma=3)
plt.imsave(OUT / "2_contours.png", edges, cmap="gray")

# 3. Les couleurs dominantes avec pourcentages
px = big.reshape(-1, 3)[::16].astype(float)
km = KMeans(n_clusters=4, n_init=3, random_state=0).fit(px)
share = np.bincount(km.labels_, minlength=4) / len(km.labels_)
order = np.argsort(-share)

fig, ax = plt.subplots(figsize=(6, 2.4))
x = 0.0
for idx in order:
    color = np.clip(km.cluster_centers_[idx] / 255, 0, 1)
    ax.add_patch(plt.Rectangle((x, 0), share[idx], 1, color=color))
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    ax.text(x + share[idx] / 2, 0.5, f"{share[idx] * 100:.0f} %",
            ha="center", va="center", fontsize=16, fontweight="bold",
            color="black" if lum > 0.55 else "white")
    x += share[idx]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
plt.savefig(OUT / "3_couleurs.png", dpi=200, bbox_inches="tight", transparent=True)
plt.close()

# 4. Les chiffres (mesures réelles calculées par le projet)
f = extract_features_from_image(crop)
lines = [
    ("Pixels neutres", f"{f['neutral_ratio'] * 100:.0f} %"),
    ("Saturation moyenne", f"{f['sat_mean'] * 100:.0f} %"),
    ("Densité de contours", f"{f['edge_density'] * 100:.1f} %"),
    ("Détails fins (FFT)", f"{f['fft_high_ratio'] * 100:.1f} %"),
    ("Complexité (entropie)", f"{f['entropy']:.2f}"),
    ("Couleurs distinctes", f"{f['n_colors_5pct']}"),
]
fig, ax = plt.subplots(figsize=(6, 6))
fig.patch.set_facecolor(DARK)
ax.set_facecolor(DARK)
ax.axis("off")
ax.text(0.5, 0.95, "≈ 60 chiffres par photo", ha="center", color=GOLD,
        fontsize=18, fontweight="bold", transform=ax.transAxes)
for i, (name, val) in enumerate(lines):
    y = 0.80 - i * 0.14
    ax.text(0.05, y, name, color=LIGHT, fontsize=16, transform=ax.transAxes)
    ax.text(0.95, y, val, color=GOLD, fontsize=20, fontweight="bold",
            ha="right", transform=ax.transAxes)
plt.savefig(OUT / "4_chiffres.png", dpi=200, bbox_inches="tight", facecolor=DARK)
plt.close()

print("\nImages créées dans :", OUT)
for name, val in lines:
    print(f"  {name}: {val}")
