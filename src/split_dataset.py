import os, shutil, random
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)

random.seed(42)
RAW, OUT, TEST_RATIO = Path("data/raw"), Path("data/split"), 0.2
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

for folder in sorted(RAW.iterdir()):
    if not folder.is_dir():
        continue
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    random.shuffle(files)
    n_test = int(len(files) * TEST_RATIO)
    for i, p in enumerate(files):
        subset = "test" if i < n_test else "train"
        dest = OUT / subset / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dest / p.name)
    print(folder.name, ":", len(files) - n_test, "train /", n_test, "test")
