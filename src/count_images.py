import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)

for s in ["train", "test"]:
    for f in sorted(Path(f"data/split/{s}").iterdir()):
        n = len(list(f.glob("*.*")))
        print(f"{s:6} {f.name:20} {n} images")
