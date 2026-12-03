import os
import imagehash
from pathlib import Path
from PIL import Image
os.chdir(Path(__file__).resolve().parent.parent)

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
items = []
for p in sorted(Path("data/raw").rglob("*.*")):
    if p.suffix.lower() not in EXTS:
        continue
    try:
        items.append((imagehash.phash(Image.open(p)), p))
    except Exception:
        print("Illisible, supprimée :", p.name)
        p.unlink()

to_delete = set()
for i in range(len(items)):
    for j in range(i + 1, len(items)):
        (h1, p1), (h2, p2) = items[i], items[j]
        if h1 - h2 < 5:
            if p1.parent == p2.parent:
                to_delete.add(p2)          # doublon dans la même classe
            else:
                to_delete.update({p1, p2}) # même image dans 2 classes : ambiguë
                print("Ambiguë (2 classes) :", p1.parent.name, "/", p2.parent.name)

for p in to_delete:
    p.unlink(missing_ok=True)
print(len(to_delete), "images supprimées")
