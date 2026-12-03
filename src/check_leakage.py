import os
import imagehash
from pathlib import Path
from PIL import Image
os.chdir(Path(__file__).resolve().parent.parent)


def hashes(subset):
    return [(imagehash.phash(Image.open(p)), p)
            for p in sorted(Path(f"data/split/{subset}").rglob("*.*"))
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]


train, test = hashes("train"), hashes("test")
n = 0
for ht, pt in test:
    for hr, pr in train:
        if ht - hr < 5:
            print("Quasi-doublon :", pt.name, "<->", pr.name)
            n += 1
            break
print(n, "images de test ont un quasi-doublon dans le train")
