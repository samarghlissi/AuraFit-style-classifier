# src/extract_features.py  (sans OpenCV)
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from skimage.color import rgb2hsv, rgb2lab, rgb2gray
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, canny
from skimage.filters import sobel_h, sobel_v
from skimage.measure import shannon_entropy
from sklearn.cluster import KMeans
import os
os.chdir(Path(__file__).resolve().parent.parent)

IMG_SIZE = 256
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_image(path):
    """Retourne une image RGB uint8 recadrée au centre, ou None si illisible."""
    try:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    except Exception:
        return None
    arr = np.asarray(img)
    m = IMG_SIZE // 8
    return arr[m:-m, m:-m]


def color_features(img):
    f = {}
    hsv = rgb2hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    hist_h, _ = np.histogram(h, bins=12, range=(0, 1))
    hist_h = hist_h / (hist_h.sum() + 1e-8)
    for i, val in enumerate(hist_h):
        f[f"hue_bin_{i}"] = val

    f["sat_mean"], f["sat_std"] = s.mean(), s.std()
    f["val_mean"], f["val_std"] = v.mean(), v.std()
    f["neutral_ratio"] = ((s < 40 / 255) | (v < 50 / 255) | (v > 220 / 255)).mean()
    f["high_sat_ratio"] = (s > 150 / 255).mean()

    lab = rgb2lab(img).reshape(-1, 3)[::8]
    km = KMeans(n_clusters=4, n_init=3, random_state=0).fit(lab)
    counts = np.bincount(km.labels_, minlength=4) / len(km.labels_)
    order = np.argsort(-counts)
    for rank, idx in enumerate(order):
        f[f"dom{rank}_ratio"] = counts[idx]
        f[f"dom{rank}_L"], f[f"dom{rank}_a"], f[f"dom{rank}_b"] = km.cluster_centers_[idx]
    f["n_colors_5pct"] = int((counts > 0.05).sum())
    return f


def texture_features(img):
    f = {}
    gray = (rgb2gray(img) * 255).astype(np.uint8)

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    for i, val in enumerate(hist):
        f[f"lbp_{i}"] = val

    g = (gray // 4).astype(np.uint8)
    glcm = graycomatrix(g, distances=[1, 3],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=64, symmetric=True, normed=True)
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        f[f"glcm_{prop}"] = np.nan_to_num(graycoprops(glcm, prop).mean())

    f["edge_density"] = canny(gray.astype(float), sigma=2).mean()
    f["entropy"] = shannon_entropy(gray)

    spec = np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2
    cy, cx = np.array(spec.shape) // 2
    yy, xx = np.ogrid[:spec.shape[0], :spec.shape[1]]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    f["fft_high_ratio"] = spec[r > 30].sum() / (spec.sum() + 1e-8)

    gf = gray.astype(float)
    gx, gy = sobel_v(gf), sobel_h(gf)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180
    oh, _ = np.histogram(ang, bins=8, range=(0, 180), weights=mag)
    oh = oh / (oh.sum() + 1e-8)
    for i, val in enumerate(oh):
        f[f"orient_{i}"] = val
    return f


def extract_features_from_image(img):
    return {**color_features(img), **texture_features(img)}


def extract_all(raw_dir, out_csv):
    raw_dir, out_csv = Path(raw_dir), Path(out_csv)
    paths = [p for p in raw_dir.rglob("*") if p.suffix.lower() in EXTS]
    rows = []
    for p in tqdm(paths, desc=raw_dir.name):
        img = load_image(p)
        if img is None:
            continue
        row = {"path": str(p), "label": p.parent.name}
        row.update(extract_features_from_image(img))
        rows.append(row)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"{len(rows)} images -> {out_csv}")


if __name__ == "__main__":
    for subset in ["train", "test"]:
        extract_all(f"data/split/{subset}", f"data/processed/features_{subset}.csv")
