import numpy as np
from src.feature_extraction import extract_features

def test_feature_dimensions_are_consistent():
    images = np.random.rand(3, 128, 128, 3).astype("float32")
    x = extract_features(images, "combined")
    assert x.shape[0] == 3 and x.shape[1] > 0 and np.isfinite(x).all()
