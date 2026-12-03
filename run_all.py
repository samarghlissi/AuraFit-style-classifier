# run_all.py : lance le pipeline dans l'ordre (fonctionne à la racine ou dans src)
import subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
ROOT = here.parent if here.name == "src" else here

STEPS = [
    "src/count_images.py",       # 1. compter les images
    "src/check_leakage.py",      # 2. vérifier l'absence de doublons train/test
    "src/extract_features.py",   # 3. photos -> chiffres
    "src/train.py",              # 4. entraînement et résultats
    "src/visuals.py",            # 5. images pour la présentation
]

for step in STEPS:
    print(f"\n===== {step} =====")
    r = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"Arrêt : erreur dans {step}")

print("\nTout est terminé. Résultats dans models/results.txt")