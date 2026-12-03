# demo.py  (démo sans Streamlit)
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import tkinter as tk
from tkinter import filedialog
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from src.extract_features import extract_features_from_image, IMG_SIZE

bundle = joblib.load("models/style_classifier.joblib")


def predict(path):
    pil = Image.open(path).convert("RGB")
    arr = np.asarray(pil.resize((IMG_SIZE, IMG_SIZE)))
    m = IMG_SIZE // 8
    arr = arr[m:-m, m:-m]
    X = pd.DataFrame([extract_features_from_image(arr)])[bundle["columns"]]
    proba = bundle["model"].predict_proba(X)[0]
    return pil, dict(zip(bundle["encoder"].classes_, proba))


def choose():
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")])
    if not path:
        return
    pil, res = predict(path)
    thumb = pil.copy()
    thumb.thumbnail((320, 320))
    photo = ImageTk.PhotoImage(thumb)
    img_label.configure(image=photo)
    img_label.image = photo
    best = max(res, key=res.get)
    lines = [f"{k} : {v * 100:.1f} %" for k, v in sorted(res.items(), key=lambda t: -t[1])]
    result_label.configure(text=f"Style prédit : {best}\n\n" + "\n".join(lines))


root = tk.Tk()
root.title("Quel est le style de cette tenue ?")
tk.Button(root, text="Choisir une photo", command=choose,
          font=("Arial", 14)).pack(padx=20, pady=15)
img_label = tk.Label(root)
img_label.pack()
result_label = tk.Label(root, text="", font=("Arial", 14), justify="left")
result_label.pack(padx=20, pady=15)
root.mainloop()