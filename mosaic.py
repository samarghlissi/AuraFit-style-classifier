# src/mosaic.py : crée une mosaïque de photos du dataset
import os, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

from PIL import Image

# ============ RÉGLAGES ============
SEED = 1          # changez ce nombre pour tirer d'autres photos
COLS, ROWS = 3, 2 # photos par style : colonnes x lignes
CELL = 120        # taille d'une vignette en pixels
GAP = 24          # espace entre les 4 blocs de style
# ==================================

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
random.seed(SEED)

split = next(d for d in (ROOT / "data").iterdir() if d.name.lower() == "split")
train = next(d for d in split.iterdir() if d.name.lower() == "train")
styles = sorted(d for d in train.iterdir() if d.is_dir())

W = len(styles) * COLS * CELL + (len(styles) - 1) * GAP
H = ROWS * CELL
canvas = Image.new("RGB", (W, H), (23, 21, 26))

for i, style in enumerate(styles):
    photos = [p for p in style.iterdir() if p.suffix.lower() in EXTS]
    random.shuffle(photos)
    for k, p in enumerate(photos[:COLS * ROWS]):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        m = min(w, h)
        im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
        im = im.resize((CELL, CELL))
        x = i * (COLS * CELL + GAP) + (k % COLS) * CELL
        y = (k // COLS) * CELL
        canvas.paste(im, (x, y))
    print("Bloc", i + 1, ":", style.name)

out = ROOT / "models" / "mosaique.png"
canvas.save(out)
print("Sauvegardé :", out)