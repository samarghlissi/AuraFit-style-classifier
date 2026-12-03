import os, shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)

SRC = Path("data/import")
RAW = Path("data/raw")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

for subset_dir in sorted(SRC.iterdir()):
    if not subset_dir.is_dir():
        continue
    for cls_dir in sorted(subset_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        dest = RAW / cls_dir.name.lower()
        dest.mkdir(parents=True, exist_ok=True)
        for p in cls_dir.iterdir():
            if p.suffix.lower() in EXTS:
                shutil.copy(p, dest / f"{subset_dir.name}_{p.name}")

for d in sorted(RAW.iterdir()):
    print(d.name, ":", len(list(d.glob("*.*"))), "images")
