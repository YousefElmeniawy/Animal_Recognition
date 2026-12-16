import numpy as np

def horizontal_flip(images: np.ndarray) -> np.ndarray:
    return images[:, :, ::-1, :].copy()

def augment_training(images: np.ndarray, y: np.ndarray, enabled: bool = True):
    if not enabled:
        return images, y
    flipped = horizontal_flip(images)
    return np.concatenate([images, flipped]), np.concatenate([y, y])
