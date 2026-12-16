import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog, local_binary_pattern

def color_features(image: np.ndarray, bins: int = 16) -> np.ndarray:
    parts = []
    for channel in range(3):
        values = image[:, :, channel]
        hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0), density=True)
        parts.extend([hist / (hist.sum() + 1e-8), [values.mean(), values.std()]])
    return np.concatenate(parts).astype(np.float32)

def hog_features(image: np.ndarray) -> np.ndarray:
    gray = rgb2gray(image)
    return hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)

def lbp_features(image: np.ndarray, bins: int = 26) -> np.ndarray:
    gray = rgb2gray(image)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=bins, range=(0, bins), density=True)
    return (hist / (hist.sum() + 1e-8)).astype(np.float32)

def raw_pixel_features(image: np.ndarray) -> np.ndarray:
    return rgb2gray(image).reshape(-1).astype(np.float32)

def extract_features(images: np.ndarray, mode: str = "combined", color_bins: int = 16) -> np.ndarray:
    rows = []
    for image in images:
        if mode == "hog": row = hog_features(image)
        elif mode == "color": row = color_features(image, color_bins)
        elif mode == "lbp": row = lbp_features(image)
        elif mode == "raw": row = raw_pixel_features(image)
        elif mode == "combined": row = np.concatenate([hog_features(image), color_features(image, color_bins), lbp_features(image)])
        else: raise ValueError(f"Unknown feature mode: {mode}")
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)
